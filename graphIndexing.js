import fs from 'fs';
import neo4j from 'neo4j-driver';
import Groq from 'groq-sdk';
import {
    PATHS,
    NEO4J_DATABASE,
    GROQ_GRAPH_MODELS,
    validateEnv,
} from './config.js';
import {
    GRAPH_SYSTEM_PROMPT,
    buildGraphExtractionPrompt,
} from './graphPrompts.js';
import {
    VALID_NODE_LABELS,
    VALID_REL_TYPES,
    validateAndNormalizeExtractions,
} from './graphSchema.js';

const EXTRACT_BATCH_SIZE = 2;
const NEO4J_UPSERT_BATCH_SIZE = 100;
const MIN_REMAINING_TPM_BUFFER = 5600;
const MODEL_COOLDOWN_FLOOR_MS = 26000;
const MAX_RETRIES = 6;

const KEY_ENTITY_REGEX = /SpaceX|xAI|OBBBA|Inflation Reduction Act|regulatory credit|tax credit|tariff|trade policy|Gigafactory|Megafactory|Fremont|Lathrop|Corpus Christi|Model [3SYX]|Cybertruck|Cybercab|Semi|Megapack|Megablock|Powerwall|Optimus|Robotaxi|FSD|AI5|Cortex|4680|LFP|lithium|Panasonic|CATL|LG|Samsung|NHTSA|DOJ|Supercharger|gross margin|average selling price|financing|foreign currency/i;

const isDryRun = process.argv.includes('--dry-run');
const isExtractOnly = process.argv.includes('--extract-only');
const isLoadOnly = process.argv.includes('--load-only');
const isForce = process.argv.includes('--force');
const isClearDb = process.argv.includes('--clear-db');

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

//  Filter 841 chunks down to high-signal chunks suited for Knowledge Graph extraction.
function selectUsefulChunks(chunks) {
    return chunks.filter((chunk) => {
        const m = chunk.metadata;

        // Skip raw financial statement tables and general disclaimers
        if (m.section === 'financial_statements' || m.section === 'general') {
            return false;
        }

        if (m.sourceFile !== 'tesla.pdf') {
            if (m.hasTable && m.section !== 'manufacturing' && m.section !== 'energy_storage') {
                return false;
            }
            if (/RECONCILIATION|ADDITIONAL INFORMATION|certain statements in this update|Forward-Looking|Non-GAAP/i.test(chunk.text)) {
                return false;
            }
            if (m.hasTable && m.section === 'energy_storage' && /In millions of USD|Q[1-4]-202/i.test(chunk.text)) {
                return false;
            }
            if (chunk.text.length < 180 && !KEY_ENTITY_REGEX.test(chunk.text)) {
                return false;
            }
            return true;
        }

        // tesla.pdf (FY25 10-K): skip cover/TOC/disclaimer, stock graph, tables, and exhibits
        if (m.pageNumber <= 4 || m.pageNumber === 32 || m.pageNumber === 33 || m.pageNumber >= 95) {
            return false;
        }
        if (m.hasTable) {
            return false;
        }
        if (m.pageNumber >= 48) {
            return /SpaceX|xAI|OBBBA|Gigafactory|Megafactory|tariff|NHTSA|DOJ|Panasonic|CATL|LG|Samsung/i.test(chunk.text);
        }
        if (m.section === 'risk_factors') {
            return KEY_ENTITY_REGEX.test(chunk.text);
        }

        return chunk.text.length >= 300 && KEY_ENTITY_REGEX.test(chunk.text);
    });
}

function parseResetDurationMs(raw) {
    if (!raw) {
        return 5000;
    }

    let totalMs = 0;
    const minMatch = raw.match(/(\d+(?:\.\d+)?)m(?!s)/);
    const secMatch = raw.match(/(\d+(?:\.\d+)?)s/);
    const msMatch = raw.match(/(\d+(?:\.\d+)?)ms/);

    if (minMatch) totalMs += Number(minMatch[1]) * 60000;
    if (secMatch) totalMs += Number(secMatch[1]) * 1000;
    if (msMatch) totalMs += Number(msMatch[1]);

    return Math.max(1500, Math.ceil(totalMs) + 600);
}


function loadExtractionStore() {
    if (isForce || !fs.existsSync(PATHS.graphExtractedPath)) {
        return { updatedAt: null, processedChunkIds: [], extractionsByChunkId: {} };
    }

    try {
        const parsed = JSON.parse(fs.readFileSync(PATHS.graphExtractedPath, 'utf8'));
        return {
            updatedAt: parsed.updatedAt || null,
            processedChunkIds: Array.isArray(parsed.processedChunkIds) ? parsed.processedChunkIds : [],
            extractionsByChunkId: parsed.extractionsByChunkId || {},
        };
    } catch {
        return { updatedAt: null, processedChunkIds: [], extractionsByChunkId: {} };
    }
}

function saveExtractionStore(store) {
    fs.mkdirSync(PATHS.dataDir, { recursive: true });
    store.updatedAt = new Date().toISOString();
    fs.writeFileSync(PATHS.graphExtractedPath, JSON.stringify(store, null, 2));
}

/**
 * Extract structured graph JSON for one chunk batch while adapting to Groq TPM headers.
 */
async function extractBatchWithModelRotation(groq, chunkBatch, chunkById, modelState, batchIndex) {
    const models = GROQ_GRAPH_MODELS;
    const userPrompt = buildGraphExtractionPrompt(chunkBatch);

    for (let attempt = 1; attempt <= MAX_RETRIES; attempt++) {
        // Pick the model with the earliest ready timestamp
        const sortedModels = [...models].sort(
            (a, b) => (modelState.get(a)?.readyAt || 0) - (modelState.get(b)?.readyAt || 0)
        );
        const selectedModel = sortedModels[(batchIndex + attempt - 1) % sortedModels.length];
        const earliestModel =
            (modelState.get(selectedModel)?.readyAt || 0) <= Date.now()
                ? selectedModel
                : sortedModels[0];

        const waitUntil = modelState.get(earliestModel)?.readyAt || 0;
        if (waitUntil > Date.now()) {
            const waitMs = waitUntil - Date.now();
            console.log(`⏳ Cooling down ${earliestModel} for ${(waitMs / 1000).toFixed(1)}s to avoid TPM limit...`);
            await sleep(waitMs);
        }

        try {
            const requestParams = {
                model: earliestModel,
                messages: [
                    { role: 'system', content: GRAPH_SYSTEM_PROMPT },
                    { role: 'user', content: userPrompt },
                ],
                response_format: { type: 'json_object' },
                temperature: 0,
                max_tokens: earliestModel.includes('gpt-oss') ? 2400 : 1800,
            };

            if (earliestModel.includes('gpt-oss')) {
                requestParams.reasoning_effort = 'low';
            }

            const { data, response } = await groq.chat.completions.create(requestParams).withResponse();

            const remainingTokens = Number(response.headers.get('x-ratelimit-remaining-tokens') || 8000);
            const resetTokensRaw = response.headers.get('x-ratelimit-reset-tokens');

            if (remainingTokens < MIN_REMAINING_TPM_BUFFER) {
                const headerMs = parseResetDurationMs(resetTokensRaw);
                const cooldownMs = Math.max(headerMs, MODEL_COOLDOWN_FLOOR_MS);
                modelState.set(earliestModel, { readyAt: Date.now() + cooldownMs });
            } else {
                modelState.set(earliestModel, { readyAt: Date.now() + 1000 });
            }

            const content = data.choices?.[0]?.message?.content || '{"extractions":[]}';
            const parsed = JSON.parse(content);
            return validateAndNormalizeExtractions(parsed, chunkById);
        } catch (error) {
            const status = error?.status;
            const msg = error?.message || String(error);

            if (status === 429) {
                const retryAfterSec = Number(error?.headers?.get?.('retry-after') || 0);
                const resetRaw = error?.headers?.get?.('x-ratelimit-reset-tokens');
                const cooldownMs = Math.max(
                    retryAfterSec > 0 ? (retryAfterSec + 2) * 1000 : 0,
                    parseResetDurationMs(resetRaw),
                    15000 * attempt
                );

                modelState.set(earliestModel, { readyAt: Date.now() + cooldownMs });
                console.warn(`⚠️ ${earliestModel} hit 429 (attempt ${attempt}/${MAX_RETRIES}); cooling ${(cooldownMs / 1000).toFixed(1)}s...`);
                if (attempt >= MAX_RETRIES) {
                    throw new Error(`Graph extraction rate-limited on all retries: ${msg}`);
                }
                continue;
            }

            // If a multi-chunk batch exceeded JSON output size or failed JSON validation, split recursively
            if ((status === 400 || error instanceof SyntaxError) && chunkBatch.length > 1) {
                console.warn(`⚠️ JSON parse/validation issue on ${chunkBatch.length}-chunk batch with ${earliestModel}; splitting into single chunks...`);
                const merged = { nodes: [], relationships: [] };
                for (const singleChunk of chunkBatch) {
                    const singleRes = await extractBatchWithModelRotation(
                        groq,
                        [singleChunk],
                        chunkById,
                        modelState,
                        batchIndex + 1
                    );
                    merged.nodes.push(...singleRes.nodes);
                    merged.relationships.push(...singleRes.relationships);
                }
                return merged;
            }

            if (attempt >= MAX_RETRIES) {
                throw new Error(`Graph extraction failed after ${MAX_RETRIES} attempts: ${msg}`);
            }

            console.warn(`⚠️ ${earliestModel} error (attempt ${attempt}/${MAX_RETRIES}): ${msg.slice(0, 140)}`);
            await sleep(2500 * attempt);
        }
    }

    throw new Error('Graph extraction exhausted retries unexpectedly.');
}

/**
 * Run LLM extraction over pending high-signal chunks and persist to data/graph_extracted.json.
 */
async function runGraphExtraction(usefulChunks) {
    validateEnv(['GROQ_API_KEY']);

    const chunkById = new Map(usefulChunks.map((c) => [c.id, c]));
    const store = loadExtractionStore();
    const processedSet = new Set(store.processedChunkIds);
    const pendingChunks = usefulChunks.filter((c) => !processedSet.has(c.id));

    console.log(`\n🧠 Graph Extraction Queue:`);
    console.log(`   Already extracted: ${usefulChunks.length - pendingChunks.length}`);
    console.log(`   Pending extraction: ${pendingChunks.length}`);

    if (pendingChunks.length === 0) {
        console.log('✨ All useful chunks are already extracted in data/graph_extracted.json.');
        return store;
    }

    const groq = new Groq({ apiKey: process.env.GROQ_API_KEY });
    const modelState = new Map(GROQ_GRAPH_MODELS.map((m) => [m, { readyAt: 0 }]));
    const totalBatches = Math.ceil(pendingChunks.length / EXTRACT_BATCH_SIZE);

    for (let i = 0; i < pendingChunks.length; i += EXTRACT_BATCH_SIZE) {
        const batch = pendingChunks.slice(i, i + EXTRACT_BATCH_SIZE);
        const batchNum = Math.floor(i / EXTRACT_BATCH_SIZE) + 1;

        console.log(`⏳ Extracting batch ${batchNum}/${totalBatches} (${batch.map((b) => b.id).join(', ')})...`);
        const normalized = await extractBatchWithModelRotation(groq, batch, chunkById, modelState, batchNum);

        for (const chunk of batch) {
            const chunkNodes = [];
            const chunkRels = normalized.relationships.filter((r) => r.props.chunkId === chunk.id);
            const neededNodeKeys = new Set();

            for (const rel of chunkRels) {
                neededNodeKeys.add(`${rel.fromLabel}:${rel.fromId}`);
                neededNodeKeys.add(`${rel.toLabel}:${rel.toId}`);
            }

            for (const node of normalized.nodes) {
                const key = `${node.label}:${node.id}`;
                if (neededNodeKeys.has(key) || node.label === 'Period') {
                    chunkNodes.push(node);
                }
            }

            store.extractionsByChunkId[chunk.id] = {
                nodes: chunkNodes,
                relationships: chunkRels,
            };
            store.processedChunkIds.push(chunk.id);
        }

        saveExtractionStore(store);
        console.log(`   ✅ Saved batch ${batchNum}/${totalBatches}: +${normalized.nodes.length} nodes, +${normalized.relationships.length} rels.`);
    }

    return store;
}

/**
 * Create uniqueness constraints and batch-upsert validated nodes & relationships into Neo4j via Cypher MERGE.
 */
async function loadGraphToNeo4j(store) {
    validateEnv(['NEO4J_URI', 'NEO4J_USERNAME', 'NEO4J_PASSWORD']);

    const driver = neo4j.driver(
        process.env.NEO4J_URI,
        neo4j.auth.basic(process.env.NEO4J_USERNAME, process.env.NEO4J_PASSWORD)
    );
    const session = driver.session({ database: NEO4J_DATABASE });

    try {
        if (isClearDb) {
            console.log('\n🧹 Clearing existing Neo4j database (--clear-db)...');
            await session.run('MATCH (n) DETACH DELETE n');
        }

        // 1. Ensure unique ID constraints for all 10 node labels
        for (const label of VALID_NODE_LABELS) {
            await session.run(
                `CREATE CONSTRAINT ${label.toLowerCase()}_id_unique IF NOT EXISTS FOR (n:${label}) REQUIRE n.id IS UNIQUE`
            );
        }

        // 2. Deduplicate nodes and relationships across all extracted chunks
        const nodeByKey = new Map();
        const relByKey = new Map();

        for (const entry of Object.values(store.extractionsByChunkId || {})) {
            for (const node of entry.nodes || []) {
                if (!VALID_NODE_LABELS.has(node.label)) continue;
                const key = `${node.label}:${node.id}`;
                const existing = nodeByKey.get(key);
                if (!existing) {
                    nodeByKey.set(key, { id: node.id, label: node.label, props: { ...node.props } });
                } else {
                    existing.props = { ...existing.props, ...node.props };
                }
            }

            for (const rel of entry.relationships || []) {
                if (
                    !VALID_REL_TYPES.has(rel.type) ||
                    !VALID_NODE_LABELS.has(rel.fromLabel) ||
                    !VALID_NODE_LABELS.has(rel.toLabel)
                ) {
                    continue;
                }
                const relKey = `${rel.type}:${rel.fromLabel}:${rel.fromId}->${rel.toLabel}:${rel.toId}:${rel.props.chunkId}`;
                relByKey.set(relKey, rel);
            }
        }

        // 3. Batch MERGE nodes grouped by label
        const nodesByLabel = new Map();
        for (const node of nodeByKey.values()) {
            if (!nodesByLabel.has(node.label)) nodesByLabel.set(node.label, []);
            nodesByLabel.get(node.label).push({ id: node.id, props: node.props });
        }

        console.log(`\n🚀 Upserting ${nodeByKey.size} unique nodes into Neo4j...`);
        for (const [label, rows] of nodesByLabel.entries()) {
            for (let i = 0; i < rows.length; i += NEO4J_UPSERT_BATCH_SIZE) {
                const batch = rows.slice(i, i + NEO4J_UPSERT_BATCH_SIZE);
                await session.run(
                    `
                    UNWIND $rows AS row
                    MERGE (n:${label} { id: row.id })
                    ON CREATE SET n += row.props, n.createdAt = datetime()
                    ON MATCH SET n += row.props, n.updatedAt = datetime()
                    `,
                    { rows: batch }
                );
            }
            console.log(`   ✅ Merged ${rows.length} :${label} nodes`);
        }

        // 4. Batch MERGE relationships grouped by (type, fromLabel, toLabel)
        const relsByPattern = new Map();
        for (const rel of relByKey.values()) {
            const patternKey = `${rel.type}|${rel.fromLabel}|${rel.toLabel}`;
            if (!relsByPattern.has(patternKey)) relsByPattern.set(patternKey, []);
            relsByPattern.get(patternKey).push({
                fromId: rel.fromId,
                toId: rel.toId,
                chunkId: rel.props.chunkId,
                period: rel.props.period,
                props: rel.props,
            });
        }

        console.log(`\n🔗 Upserting ${relByKey.size} relationships into Neo4j...`);
        for (const [patternKey, rows] of relsByPattern.entries()) {
            const [relType, fromLabel, toLabel] = patternKey.split('|');
            for (let i = 0; i < rows.length; i += NEO4J_UPSERT_BATCH_SIZE) {
                const batch = rows.slice(i, i + NEO4J_UPSERT_BATCH_SIZE);
                await session.run(
                    `
                    UNWIND $rows AS row
                    MATCH (a:${fromLabel} { id: row.fromId }), (b:${toLabel} { id: row.toId })
                    MERGE (a)-[r:${relType} { chunkId: row.chunkId, period: row.period }]->(b)
                    SET r += row.props
                    `,
                    { rows: batch }
                );
            }
            console.log(`   ✅ Merged ${rows.length} (:${fromLabel})-[:${relType}]->(:${toLabel})`);
        }

        // 5. Print final Neo4j database summary
        const nodeStats = await session.run(
            'MATCH (n) RETURN labels(n)[0] AS label, count(n) AS count ORDER BY count DESC'
        );
        const relStats = await session.run(
            'MATCH ()-[r]->() RETURN type(r) AS type, count(r) AS count ORDER BY count DESC'
        );

        console.log('\n🎉 Neo4j Graph Summary:');
        console.log(
            '   Nodes:',
            Object.fromEntries(nodeStats.records.map((r) => [r.get('label'), r.get('count').toNumber()]))
        );
        console.log(
            '   Relationships:',
            Object.fromEntries(relStats.records.map((r) => [r.get('type'), r.get('count').toNumber()]))
        );
    } finally {
        await session.close();
        await driver.close();
    }
}

async function main() {
    if (!fs.existsSync(PATHS.chunksPath)) {
        throw new Error(`Chunk store not found at ${PATHS.chunksPath}. Run "node indexing.js" first.`);
    }

    const chunkStore = JSON.parse(fs.readFileSync(PATHS.chunksPath, 'utf8'));
    const allChunks = chunkStore.chunks || [];
    const usefulChunks = selectUsefulChunks(allChunks);

    console.log(`📚 Loaded ${allChunks.length} chunks from ${PATHS.chunksPath}`);
    console.log(`🎯 Selected ${usefulChunks.length} high-signal chunks for Knowledge Graph extraction`);

    const byPeriod = {};
    for (const c of usefulChunks) {
        byPeriod[c.metadata.period] = (byPeriod[c.metadata.period] || 0) + 1;
    }
    console.log('📅 Selected chunks by period:', byPeriod);

    if (isDryRun) {
        const estBatches = Math.ceil(usefulChunks.length / EXTRACT_BATCH_SIZE);
        console.log(`\n🧪 Dry run complete (0 API calls made).`);
        console.log(`   Batch size: ${EXTRACT_BATCH_SIZE} chunks -> ${estBatches} Groq batches`);
        console.log(`   Models rotated: ${GROQ_GRAPH_MODELS.join(', ')}`);
        return;
    }

    const extractionStore = isLoadOnly
        ? loadExtractionStore()
        : await runGraphExtraction(usefulChunks);

    if (isExtractOnly) {
        console.log(`\n💾 Extraction-only complete. Saved to ${PATHS.graphExtractedPath}`);
        return;
    }

    await loadGraphToNeo4j(extractionStore);
}

main().catch((error) => {
    console.error('❌ Graph indexing failed:', error.message);
    process.exit(1);
});
