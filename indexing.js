import fs from 'fs';
import path from 'path';
import { PDFLoader } from '@langchain/community/document_loaders/fs/pdf';
import { GoogleGenerativeAIEmbeddings } from '@langchain/google-genai';
import { Pinecone } from '@pinecone-database/pinecone';
import {
    PATHS,
    PINECONE_NAMESPACE,
    EMBEDDING_MODEL,
    validateEnv,
} from './config.js';
import { chunkDocument } from './chunker.js';

const EMBED_BATCH_SIZE = 10;
const EMBED_DELAY_MS = 6500;
const UPSERT_BATCH_SIZE = 20;
const EXPECTED_DIMENSION = 3072;
const MAX_RETRIES = 7;

const isDryRun = process.argv.includes('--dry-run');
const isForceReindex = process.argv.includes('--force');

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/**
 * Load checkpoint mapping chunk IDs to their indexed content hashes.
 */
function loadCheckpoint() {
    if (isForceReindex || !fs.existsSync(PATHS.checkpointPath)) {
        return {};
    }

    try {
        const data = JSON.parse(fs.readFileSync(PATHS.checkpointPath, 'utf8'));
        return data.namespace === PINECONE_NAMESPACE && data.indexed ? data.indexed : {};
    } catch {
        return {};
    }
}

/**
 * Persist indexing progress so interrupted runs resume without re-embedding uploaded chunks.
 */
function saveCheckpoint(indexedMap) {
    fs.mkdirSync(PATHS.dataDir, { recursive: true });
    fs.writeFileSync(
        PATHS.checkpointPath,
        JSON.stringify(
            {
                namespace: PINECONE_NAMESPACE,
                updatedAt: new Date().toISOString(),
                indexed: indexedMap,
            },
            null,
            2
        )
    );
}

/**
 * Retry wrapper with exponential backoff + jitter for rate-limit (429) and transient errors.
 */
async function withRateLimitRetry(fn, label) {
    let attempt = 0;

    while (true) {
        try {
            return await fn();
        } catch (error) {
            attempt += 1;
            const message = error?.message || String(error);
            const isRateLimit =
                error?.status === 429 ||
                /429|RESOURCE_EXHAUSTED|rate limit|quota/i.test(message);
            const isTransient =
                isRateLimit ||
                error?.status >= 500 ||
                /ECONNRESET|ETIMEDOUT|fetch failed/i.test(message);

            if (!isTransient || attempt > MAX_RETRIES) {
                throw error;
            }

            const baseWaitMs = isRateLimit ? 12000 : 2500;
            const waitMs = Math.min(65000, baseWaitMs * 2 ** (attempt - 1)) + Math.floor(Math.random() * 1000);
            console.warn(`⏳ ${label} hit ${isRateLimit ? 'rate limit' : 'transient error'} (attempt ${attempt}/${MAX_RETRIES}): ${message.slice(0, 140)}. Waiting ${(waitMs / 1000).toFixed(1)}s...`);
            await sleep(waitMs);
        }
    }
}

/**
 * Call Gemini batchEmbedContents directly so rate-limit errors are thrown instead of
 * being swallowed into empty [] vectors by LangChain's Promise.allSettled wrapper.
 */
async function embedBatchStrict(embeddings, texts) {
    const requests = texts.map((text) => embeddings._convertToContent(text));
    const response = await embeddings.client.batchEmbedContents({ requests });
    const vectors = (response?.embeddings || []).map((item) => item?.values || []);

    if (vectors.length !== texts.length) {
        throw new Error(`Expected ${texts.length} embeddings, got ${vectors.length}`);
    }

    for (let i = 0; i < vectors.length; i++) {
        if (!Array.isArray(vectors[i]) || vectors[i].length !== EXPECTED_DIMENSION) {
            throw new Error(
                `Invalid embedding dimension at index ${i}: got ${vectors[i]?.length ?? 0}, expected ${EXPECTED_DIMENSION}`
            );
        }
    }

    return vectors;
}

/**
 * Load all PDFs from docs/ and produce structural chunks + local BM25 chunk store.
 */
async function buildAllChunks() {
    if (!fs.existsSync(PATHS.docsDir)) {
        throw new Error(`Docs directory not found: ${PATHS.docsDir}`);
    }

    const pdfFiles = fs
        .readdirSync(PATHS.docsDir)
        .filter((file) => file.toLowerCase().endsWith('.pdf'))
        .sort();

    if (pdfFiles.length === 0) {
        throw new Error(`No PDF files found in ${PATHS.docsDir}`);
    }

    const allChunks = [];
    const sectionCounts = {};

    console.log(`📚 Found ${pdfFiles.length} PDFs in ${PATHS.docsDir}\n`);

    for (const fileName of pdfFiles) {
        const fullPath = path.join(PATHS.docsDir, fileName);
        const pages = await new PDFLoader(fullPath).load();
        const { docMeta, records } = chunkDocument(fileName, pages);

        allChunks.push(...records);

        for (const record of records) {
            const sec = record.metadata.section;
            sectionCounts[sec] = (sectionCounts[sec] || 0) + 1;
        }

        console.log(
            `  📄 ${fileName.padEnd(28)} | ${docMeta.docType.padEnd(16)} | ${docMeta.quarter} ${docMeta.fiscalYear} | ${String(pages.length).padStart(3)} pages -> ${records.length} structural chunks`
        );
    }

    // Persist chunks locally for zero-API BM25 + metadata hybrid search in query.js
    fs.mkdirSync(PATHS.dataDir, { recursive: true });
    fs.writeFileSync(
        PATHS.chunksPath,
        JSON.stringify(
            {
                generatedAt: new Date().toISOString(),
                namespace: PINECONE_NAMESPACE,
                totalChunks: allChunks.length,
                chunks: allChunks,
            },
            null,
            2
        )
    );

    console.log(`\n✅ Total structural chunks: ${allChunks.length}`);
    console.log('📊 Section distribution:', sectionCounts);
    console.log(`💾 Saved local BM25 chunk store to ${PATHS.chunksPath}`);

    return allChunks;
}

async function indexing() {
    const chunks = await buildAllChunks();

    if (isDryRun) {
        const estimatedBatches = Math.ceil(chunks.length / EMBED_BATCH_SIZE);
        console.log(`\n🧪 Dry run complete (0 API calls made).`);
        console.log(`   Target Pinecone namespace: "${PINECONE_NAMESPACE}"`);
        console.log(`   Estimated embedding batches (${EMBED_BATCH_SIZE}/batch): ${estimatedBatches}`);
        return;
    }

    validateEnv(['GEMINI_API_KEY', 'PINECONE_API_KEY', 'PINECONE_INDEX_NAME']);

    const checkpoint = loadCheckpoint();
    const pendingChunks = chunks.filter((chunk) => checkpoint[chunk.id] !== chunk.contentHash);

    console.log(`\n🎯 Target Pinecone namespace: "${PINECONE_NAMESPACE}"`);
    console.log(`🔍 Already indexed (unchanged): ${chunks.length - pendingChunks.length}`);
    console.log(`🚀 Chunks pending embedding & upsert: ${pendingChunks.length}\n`);

    if (pendingChunks.length === 0) {
        console.log('✨ Everything is already up to date! Use --force to re-embed all chunks.');
        return;
    }

    const embeddings = new GoogleGenerativeAIEmbeddings({
        apiKey: process.env.GEMINI_API_KEY,
        model: EMBEDDING_MODEL,
    });

    const pinecone = new Pinecone({ apiKey: process.env.PINECONE_API_KEY });
    const namespaceIndex = pinecone.Index(process.env.PINECONE_INDEX_NAME).namespace(PINECONE_NAMESPACE);

    const chunkById = new Map(pendingChunks.map((chunk) => [chunk.id, chunk]));
    const totalBatches = Math.ceil(pendingChunks.length / EMBED_BATCH_SIZE);
    let pendingUpserts = [];

    for (let i = 0; i < pendingChunks.length; i += EMBED_BATCH_SIZE) {
        const batch = pendingChunks.slice(i, i + EMBED_BATCH_SIZE);
        const batchNumber = Math.floor(i / EMBED_BATCH_SIZE) + 1;
        const texts = batch.map((chunk) => chunk.text);

        console.log(`⏳ Embedding batch ${batchNumber}/${totalBatches} (${batch.length} chunks)...`);
        const vectors = await withRateLimitRetry(
            () => embedBatchStrict(embeddings, texts),
            `Embedding batch ${batchNumber}/${totalBatches}`
        );

        for (let idx = 0; idx < batch.length; idx++) {
            pendingUpserts.push({
                id: batch[idx].id,
                values: vectors[idx],
                metadata: batch[idx].metadata,
            });
        }

        // Flush to Pinecone once we reach UPSERT_BATCH_SIZE or finish the final batch
        const isLastBatch = i + EMBED_BATCH_SIZE >= pendingChunks.length;
        if (pendingUpserts.length >= UPSERT_BATCH_SIZE || isLastBatch) {
            const upsertChunk = pendingUpserts;
            pendingUpserts = [];

            await withRateLimitRetry(
                () => namespaceIndex.upsert(upsertChunk),
                `Pinecone upsert (${upsertChunk.length} records)`
            );

            for (const item of upsertChunk) {
                const matched = chunkById.get(item.id);
                if (matched) {
                    checkpoint[item.id] = matched.contentHash;
                }
            }
            saveCheckpoint(checkpoint);
            console.log(`   ✅ Upserted ${upsertChunk.length} vectors & saved checkpoint.`);
        }

        if (!isLastBatch) {
            await sleep(EMBED_DELAY_MS);
        }
    }

    const stats = await pinecone.Index(process.env.PINECONE_INDEX_NAME).describeIndexStats();
    console.log('\n🎉 Indexing complete! Index stats:', JSON.stringify(stats.namespaces));
}

indexing().catch((error) => {
    console.error('❌ Indexing failed:', error.message);
    process.exit(1);
});
