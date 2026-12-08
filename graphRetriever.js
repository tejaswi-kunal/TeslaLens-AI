import fs from 'fs';
import neo4j from 'neo4j-driver';
import { PATHS, NEO4J_DATABASE } from './config.js';
import {
    VALID_NODE_LABELS,
    VALID_REL_TYPES,
    REL_ENDPOINT_RULES,
    canonicalizeNode,
} from './graphSchema.js';
import { normalizePeriodTag } from './retriever.js';

const MAX_GRAPH_ROWS = 28;
const MAX_HOPS = 3;
const PERIOD_CHRONO_ORDER = new Map([
    ['Q1-25', 1], ['Q2-25', 2], ['Q3-25', 3], ['Q4-25', 4], ['FY-25', 5],
    ['Q1-26', 6], ['Q2-26', 7], ['Q3-26', 8],
]);


function loadChunkMetaMap() {
    const map = new Map();
    if (!fs.existsSync(PATHS.chunksPath)) {
        return map;
    }
    try {
        const raw = JSON.parse(fs.readFileSync(PATHS.chunksPath, 'utf8'));
        for (const chunk of raw.chunks || []) {
            map.set(chunk.id, {
                section: chunk.metadata?.section,
                heading: chunk.metadata?.heading,
            });
        }
    } catch {
        // Ignore if chunks.json cannot be read
    }
    return map;
}

const chunkMetaById = loadChunkMetaMap();


function resolveEntitySearch(rawNameOrId, label) {
    if (!rawNameOrId || typeof rawNameOrId !== 'string') {
        return null;
    }

    const trimmed = rawNameOrId.trim();
    if (!trimmed) {
        return null;
    }

    const fakeMeta = { period: trimmed.toUpperCase(), quarter: 'FY', fiscalYear: 2025 };
    const canonical = VALID_NODE_LABELS.has(label)
        ? canonicalizeNode({ id: trimmed, name: trimmed, label }, fakeMeta)
        : null;

    const id = canonical?.id || trimmed.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_+|_+$/g, '');
    const nameLower = (canonical?.props?.name || trimmed).toLowerCase();
    const words = nameLower
        .replace(/[^a-z0-9\s]+/g, ' ')
        .split(/\s+/)
        .filter((w) => w.length >= 3);

    return {
        id,
        nameLower,
        rawLower: trimmed.toLowerCase(),
        words: [...new Set(words)].slice(0, 4),
    };
}


function buildNodeFilterClause(alias, rawNameOrId, label, paramPrefix, params) {
    const resolved = resolveEntitySearch(rawNameOrId, label);
    if (!resolved) {
        return null;
    }

    const idParam = `${paramPrefix}_id`;
    const nameParam = `${paramPrefix}_name`;
    const rawParam = `${paramPrefix}_raw`;
    const wordsParam = `${paramPrefix}_words`;

    params[idParam] = resolved.id;
    params[nameParam] = resolved.nameLower;
    params[rawParam] = resolved.rawLower;
    params[wordsParam] = resolved.words;

    const wordClause =
        resolved.words.length > 0
            ? ` OR ALL(w IN $${wordsParam} WHERE toLower(coalesce(${alias}.name, '')) CONTAINS w OR toLower(coalesce(${alias}.id, '')) CONTAINS w)`
            : '';

    return `(${alias}.id = $${idParam} OR toLower(coalesce(${alias}.name, '')) CONTAINS $${nameParam} OR toLower(coalesce(${alias}.name, '')) CONTAINS $${rawParam} OR toLower(coalesce(${alias}.id, '')) CONTAINS $${idParam}${wordClause})`;
}

/**
 * Validate a step against the ontology; auto-flip if the LLM reversed endpoints for a valid relType.
 */
function normalizeStep(rawStep) {
    if (!rawStep || typeof rawStep !== 'object') {
        return null;
    }

    const relType = String(rawStep.relType || '').trim().toUpperCase();
    let fromLabel = String(rawStep.fromLabel || '').trim();
    let toLabel = String(rawStep.toLabel || '').trim();
    let fromNameOrId = rawStep.fromNameOrId ?? rawStep.fromId ?? null;
    let toNameOrId = rawStep.toNameOrId ?? rawStep.toId ?? null;

    if (!VALID_REL_TYPES.has(relType)) {
        return null;
    }

    const rule = REL_ENDPOINT_RULES[relType];
    const directValid = rule.from.includes(fromLabel) && rule.to.includes(toLabel);

    if (!directValid) {
        const reversedValid = rule.from.includes(toLabel) && rule.to.includes(fromLabel);
        if (!reversedValid) {
            return null;
        }
        // Auto-correct flipped endpoints
        [fromLabel, toLabel] = [toLabel, fromLabel];
        [fromNameOrId, toNameOrId] = [toNameOrId, fromNameOrId];
    }

    return {
        fromLabel,
        fromNameOrId: fromNameOrId ? String(fromNameOrId).trim() : null,
        relType,
        toLabel,
        toNameOrId: toNameOrId ? String(toNameOrId).trim() : null,
    };
}

function formatEdgeRecord(fromNode, relType, relObj, toNode, compactEvidence = false) {
    const props = relObj?.properties || {};
    const evidenceText = props.evidence ? String(props.evidence) : undefined;
    const chunkInfo = props.chunkId ? chunkMetaById.get(props.chunkId) : null;

    const record = {
        from: fromNode?.properties?.name || fromNode?.properties?.id || '',
        fromType: fromNode?.labels?.[0] || '',
        relation: relType,
        to: toNode?.properties?.name || toNode?.properties?.id || '',
        toType: toNode?.labels?.[0] || '',
    };

    const keepFields = ['status', 'capacity', 'milestone', 'role', 'direction', 'metric', 'severity', 'detail', 'summary', 'period', 'sourceFile', 'pageNumber'];
    for (const field of keepFields) {
        const val = props[field];
        if (val !== undefined && val !== null && val !== '') {
            record[field] = neo4j.isInt(val) ? val.toNumber() : val;
        }
    }

    if (chunkInfo?.section) {
        record.section = chunkInfo.section;
    }
    if (chunkInfo?.heading) {
        record.heading = chunkInfo.heading;
    }

    if (evidenceText) {
        record.evidence =
            compactEvidence && evidenceText.length > 130
                ? `${evidenceText.slice(0, 130)}...`
                : evidenceText;
    }

    return record;
}


function createGraphRetriever() {
    const driver = neo4j.driver(
        process.env.NEO4J_URI,
        neo4j.auth.basic(process.env.NEO4J_USERNAME, process.env.NEO4J_PASSWORD)
    );

    async function executePathQuery(session, querySpec, periods, direction, limit) {
        const rawSteps = Array.isArray(querySpec.steps) ? querySpec.steps.slice(0, MAX_HOPS) : [];
        const steps = rawSteps.map(normalizeStep).filter(Boolean);
        if (steps.length === 0) {
            return [];
        }

        // Verify consecutive steps chain cleanly on shared label (if mismatched, fall back to separate 1-hop)
        for (let i = 1; i < steps.length; i++) {
            if (steps[i].fromLabel !== steps[i - 1].toLabel) {
                steps.length = i;
                break;
            }
        }

        const params = { limit: neo4j.int(limit) };
        const whereClauses = [];

        let matchPattern = `(n0:${steps[0].fromLabel})`;
        for (let i = 0; i < steps.length; i++) {
            const s = steps[i];
            matchPattern += `-[r${i}:${s.relType}]->(n${i + 1}:${s.toLabel})`;

            if (s.fromNameOrId) {
                const clause = buildNodeFilterClause(`n${i}`, s.fromNameOrId, s.fromLabel, `from${i}`, params);
                if (clause) whereClauses.push(clause);
            }
            if (s.toNameOrId) {
                const clause = buildNodeFilterClause(`n${i + 1}`, s.toNameOrId, s.toLabel, `to${i}`, params);
                if (clause) whereClauses.push(clause);
            }
        }

        if (periods.length > 0) {
            params.periods = periods;
            const periodChecks = steps.map((_, i) => `r${i}.period IN $periods`);
            whereClauses.push(`(${periodChecks.join(' OR ')})`);
        }

        if (direction) {
            params.direction = direction;
            const dirChecks = steps.map((s, i) =>
                s.relType === 'AFFECTS' ? `toLower(coalesce(r${i}.direction, '')) = $direction` : null
            ).filter(Boolean);
            if (dirChecks.length > 0) {
                whereClauses.push(`(${dirChecks.join(' OR ')})`);
            }
        }

        const nodeAliases = steps.map((_, i) => `n${i}`).concat([`n${steps.length}`]);
        const relAliases = steps.map((_, i) => `r${i}`);
        const whereSql = whereClauses.length > 0 ? `WHERE ${whereClauses.join(' AND ')}` : '';

        const cypher = `
            MATCH ${matchPattern}
            ${whereSql}
            RETURN ${nodeAliases.join(', ')}, ${relAliases.join(', ')}
            LIMIT $limit
        `;

        const res = await session.run(cypher, params);
        const rows = [];

        for (const rec of res.records) {
            if (steps.length === 1) {
                rows.push(
                    formatEdgeRecord(rec.get('n0'), steps[0].relType, rec.get('r0'), rec.get('n1'))
                );
            } else {
                const hops = steps.map((s, i) =>
                    formatEdgeRecord(rec.get(`n${i}`), s.relType, rec.get(`r${i}`), rec.get(`n${i + 1}`), true)
                );
                rows.push({ path: hops });
            }
        }

        return rows;
    }

    async function executeIntersectionQuery(session, querySpec, periods, limit) {
        const rawSteps = Array.isArray(querySpec.steps) ? querySpec.steps.slice(0, 3) : [];
        const steps = rawSteps.map(normalizeStep).filter(Boolean);
        if (steps.length < 2) {
            return executePathQuery(session, querySpec, periods, null, limit);
        }

        const sharedFrom = steps.every((s) => s.fromLabel === steps[0].fromLabel && s.toNameOrId);
        const sharedTo = !sharedFrom && steps.every((s) => s.toLabel === steps[0].toLabel && s.fromNameOrId);

        if (!sharedFrom && !sharedTo) {
            return executePathQuery(session, { ...querySpec, steps: [steps[0]] }, periods, null, limit);
        }

        const params = { limit: neo4j.int(limit) };
        const whereClauses = [];
        const matchParts = [];
        const returnVars = ['anchor'];

        if (sharedFrom) {
            matchParts.push(`(anchor:${steps[0].fromLabel})`);
            steps.forEach((s, i) => {
                matchParts.push(`(anchor)-[r${i}:${s.relType}]->(t${i}:${s.toLabel})`);
                const clause = buildNodeFilterClause(`t${i}`, s.toNameOrId, s.toLabel, `t${i}`, params);
                if (clause) whereClauses.push(clause);
                returnVars.push(`r${i}`, `t${i}`);
            });
        } else {
            matchParts.push(`(anchor:${steps[0].toLabel})`);
            steps.forEach((s, i) => {
                matchParts.push(`(s${i}:${s.fromLabel})-[r${i}:${s.relType}]->(anchor)`);
                const clause = buildNodeFilterClause(`s${i}`, s.fromNameOrId, s.fromLabel, `s${i}`, params);
                if (clause) whereClauses.push(clause);
                returnVars.push(`s${i}`, `r${i}`);
            });
        }

        if (periods.length > 0) {
            params.periods = periods;
            const checks = steps.map((_, i) => `r${i}.period IN $periods`);
            whereClauses.push(`(${checks.join(' OR ')})`);
        }

        const cypher = `
            MATCH ${matchParts.join(', ')}
            ${whereClauses.length > 0 ? `WHERE ${whereClauses.join(' AND ')}` : ''}
            RETURN ${returnVars.join(', ')}
            LIMIT $limit
        `;

        const res = await session.run(cypher, params);
        const rows = [];

        for (const rec of res.records) {
            const anchor = rec.get('anchor');
            const matches = steps.map((s, i) => {
                const rel = rec.get(`r${i}`);
                if (sharedFrom) {
                    return formatEdgeRecord(anchor, s.relType, rel, rec.get(`t${i}`), true);
                }
                return formatEdgeRecord(rec.get(`s${i}`), s.relType, rel, anchor, true);
            });
            rows.push({
                sharedEntity: anchor.properties?.name || anchor.properties?.id,
                sharedType: anchor.labels?.[0] || 'Entity',
                connections: matches,
            });
        }

        return rows;
    }

    async function executeNeighborhoodQuery(session, querySpec, periods, limit) {
        const entityNameOrId = querySpec.entityNameOrId || querySpec.entity;
        if (!entityNameOrId) {
            return [];
        }

        const rawLabel = String(querySpec.entityLabel || '').trim();
        const label = VALID_NODE_LABELS.has(rawLabel) ? rawLabel : null;
        const labelPattern = label ? `:${label}` : '';

        const params = { limit: neo4j.int(limit) };
        const whereClauses = [
            buildNodeFilterClause('n', entityNameOrId, label || 'Product', 'ent', params),
        ].filter(Boolean);

        if (periods.length > 0) {
            params.periods = periods;
            whereClauses.push('(r.period IS NULL OR r.period IN $periods)');
        }

        const cypher = `
            MATCH (n${labelPattern})-[r]-(m)
            WHERE ${whereClauses.join(' AND ')}
            RETURN n, type(r) AS relType, startNode(r) = n AS isOutgoing, r, m
            LIMIT $limit
        `;

        const res = await session.run(cypher, params);
        return res.records.map((rec) => {
            const n = rec.get('n');
            const m = rec.get('m');
            const relType = rec.get('relType');
            const isOutgoing = rec.get('isOutgoing');
            const rel = rec.get('r');
            return isOutgoing
                ? formatEdgeRecord(n, relType, rel, m, true)
                : formatEdgeRecord(m, relType, rel, n, true);
        });
    }

    async function queryGraph({ queries = [], periods = [] } = {}) {
        const cleanQueries = (Array.isArray(queries) ? queries : [queries]).filter(Boolean).slice(0, 5);
        if (cleanQueries.length === 0) {
            return { results: [], queryCount: 0 };
        }

        const globalPeriods = (Array.isArray(periods) ? periods : [])
            .map(normalizePeriodTag)
            .filter(Boolean);

        const session = driver.session({ database: NEO4J_DATABASE });
        const perQueryBuckets = [];
        const perQueryLimit =
            cleanQueries.length > 1
                ? Math.max(5, Math.floor(MAX_GRAPH_ROWS / cleanQueries.length))
                : MAX_GRAPH_ROWS;

        try {
            for (const q of cleanQueries) {
                const mode = String(q.mode || 'path').toLowerCase();
                const qPeriods = (Array.isArray(q.periods) ? q.periods : globalPeriods)
                    .map(normalizePeriodTag)
                    .filter(Boolean);
                const direction = q.direction ? String(q.direction).trim().toLowerCase() : null;
                const limit = Math.min(MAX_GRAPH_ROWS, Math.max(5, Number(q.limit) || perQueryLimit));

                let rows = [];
                if (mode === 'intersection') {
                    rows = await executeIntersectionQuery(session, q, qPeriods, limit);
                } else if (mode === 'entity_neighborhood') {
                    rows = await executeNeighborhoodQuery(session, q, qPeriods, limit);
                } else if (mode === 'timeline') {
                    rows =
                        Array.isArray(q.steps) && q.steps.length > 0
                            ? await executePathQuery(session, q, qPeriods, direction, limit)
                            : await executeNeighborhoodQuery(session, q, qPeriods, limit);
                    rows.sort((a, b) => (PERIOD_CHRONO_ORDER.get(a.period) || 99) - (PERIOD_CHRONO_ORDER.get(b.period) || 99));
                } else {
                    rows = await executePathQuery(session, q, qPeriods, direction, limit);
                }

                perQueryBuckets.push(rows);
            }

            // Round-robin interleave across sub-queries so Query 1 never starves Query 2..N
            const allRows = [];
            const seenKeys = new Set();
            let depth = 0;
            while (allRows.length < MAX_GRAPH_ROWS) {
                let addedAny = false;
                for (const bucket of perQueryBuckets) {
                    if (depth < bucket.length) {
                        const row = bucket[depth];
                        const key = JSON.stringify(row);
                        if (!seenKeys.has(key)) {
                            seenKeys.add(key);
                            allRows.push(row);
                        }
                        addedAny = true;
                        if (allRows.length >= MAX_GRAPH_ROWS) {
                            break;
                        }
                    }
                }
                if (!addedAny) {
                    break;
                }
                depth += 1;
            }

            return {
                results: allRows,
                queryCount: cleanQueries.length,
            };
        } finally {
            await session.close();
        }
    }

    async function close() {
        await driver.close();
    }

    return { queryGraph, close };
}

export {
    resolveEntitySearch,
    normalizeStep,
    createGraphRetriever,
};
