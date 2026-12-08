import fs from 'fs';
import { Pinecone } from '@pinecone-database/pinecone';
import { GoogleGenerativeAIEmbeddings } from '@langchain/google-genai';
import {
    PATHS,
    PINECONE_NAMESPACE,
    EMBEDDING_MODEL,
} from './config.js';

const VALID_PERIODS = new Set([
    'Q1-25', 'Q2-25', 'Q3-25', 'Q4-25',
    'Q1-26', 'Q2-26', 'Q3-26',
    'FY-25',
]);

const VALID_SECTIONS = new Set([
    'financial_summary',
    'financial_statements',
    'automotive',
    'energy_storage',
    'services',
    'manufacturing',
    'ai_autonomy',
    'outlook',
    'risk_factors',
    'business_overview',
    'general',
]);

const RERANK_MODEL = 'bge-reranker-v2-m3';
const RERANK_SCORE_THRESHOLD = 0.12;
const DENSE_TOP_K = 12;
const BM25_TOP_K = 12;
const RRF_K = 60;
const MAX_CANDIDATES_TO_RERANK = 30;
const MAX_RETURNED_CHUNKS = 6;
const MAX_CONTEXT_CHARS = 7200;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/**
 * Normalize explicit period strings like "Q1-26", "Q1 2026", "FY25", or "2025 10-K"
 * into canonical period tags ("Q1-26", "FY-25", etc.).
 */
function normalizePeriodTag(raw) {
    if (!raw || typeof raw !== 'string') {
        return null;
    }

    const cleaned = raw.trim().toUpperCase();
    if (VALID_PERIODS.has(cleaned)) {
        return cleaned;
    }

    const qMatch = cleaned.match(/^Q([1-4])[-\s_]*(?:20)?(\d{2})$/);
    if (qMatch) {
        const tag = `Q${qMatch[1]}-${qMatch[2]}`;
        return VALID_PERIODS.has(tag) ? tag : null;
    }

    const fyMatch = cleaned.match(/^(?:FY|10-?K)[-\s_]*(?:20)?(\d{2})$/) || cleaned.match(/^(?:20)?(25)[-\s_]*10-?K$/);
    if (fyMatch) {
        const tag = `FY-${fyMatch[1]}`;
        return VALID_PERIODS.has(tag) ? tag : null;
    }

    return null;
}

/**
 * Extract any period tags (e.g. "Q1-26", "Q1 2026") mentioned inside query strings
 * so comparison queries automatically preserve balanced per-period coverage.
 */
function inferPeriodsFromQueries(queries) {
    const found = new Set();
    for (const q of queries) {
        const text = String(q || '');
        const qMatches = text.matchAll(/\bQ([1-4])[-\s_]*(?:20)?(2[56])\b/gi);
        for (const m of qMatches) {
            const tag = `Q${m[1]}-${m[2]}`;
            if (VALID_PERIODS.has(tag)) {
                found.add(tag);
            }
        }
        if (/\b(?:FY[-\s_]*(?:20)?25|2025\s*10-?K|FY\s*2025)\b/i.test(text)) {
            found.add('FY-25');
        }
    }
    return [...found];
}

/**
 * Normalize arrays of periods or sections, ignoring unknown values.
 */
function normalizeFilters({ periods = [], sections = [], requireTable = false } = {}) {
    const cleanPeriods = [...new Set(
        (Array.isArray(periods) ? periods : [])
            .map(normalizePeriodTag)
            .filter(Boolean)
    )];

    const cleanSections = [...new Set(
        (Array.isArray(sections) ? sections : [])
            .map((s) => String(s || '').trim().toLowerCase())
            .filter((s) => VALID_SECTIONS.has(s))
    )];

    return {
        periods: cleanPeriods,
        sections: cleanSections,
        requireTable: Boolean(requireTable),
    };
}

/**
 * Tokenize text for BM25 keyword scoring while keeping financial numbers and quarters intact.
 */
function tokenize(text) {
    return (text || '')
        .toLowerCase()
        .replace(/[^a-z0-9.\-$%]+/g, ' ')
        .split(/\s+/)
        .filter((token) => token.length > 1 || /^\d$/.test(token));
}

/**
 * Build an in-memory BM25 index over the locally persisted structural chunks.
 */
function loadBm25Index() {
    if (!fs.existsSync(PATHS.chunksPath)) {
        throw new Error(`Chunk store not found at ${PATHS.chunksPath}. Run "node indexing.js" first.`);
    }

    const raw = JSON.parse(fs.readFileSync(PATHS.chunksPath, 'utf8'));
    const chunks = raw.chunks || [];

    const docTermFreqs = [];
    const docLengths = [];
    const docFreq = new Map();
    let totalLength = 0;

    for (const chunk of chunks) {
        const tokens = tokenize(chunk.text);
        const tf = new Map();

        for (const token of tokens) {
            tf.set(token, (tf.get(token) || 0) + 1);
        }

        for (const term of tf.keys()) {
            docFreq.set(term, (docFreq.get(term) || 0) + 1);
        }

        docTermFreqs.push(tf);
        docLengths.push(tokens.length);
        totalLength += tokens.length;
    }

    const avgDocLength = chunks.length > 0 ? totalLength / chunks.length : 1;
    const chunkById = new Map(chunks.map((c) => [c.id, c]));

    return { chunks, chunkById, docTermFreqs, docLengths, docFreq, avgDocLength };
}

/**
 * Check whether a chunk matches optional metadata filters.
 */
function matchesFilter(metadata, { periods, sections }) {
    if (periods.length > 0 && !periods.includes(metadata.period)) {
        return false;
    }
    if (sections.length > 0 && !sections.includes(metadata.section)) {
        return false;
    }
    return true;
}

/**
 * Score chunks using BM25 over the filtered candidate set.
 */
function searchBm25(bm25Index, query, filter, topK = BM25_TOP_K) {
    const queryTokens = [...new Set(tokenize(query))];
    if (queryTokens.length === 0) {
        return [];
    }

    const N = bm25Index.chunks.length;
    const k1 = 1.5;
    const b = 0.75;
    const scored = [];

    for (let i = 0; i < N; i++) {
        const chunk = bm25Index.chunks[i];
        if (!matchesFilter(chunk.metadata, filter)) {
            continue;
        }

        const tf = bm25Index.docTermFreqs[i];
        const docLen = bm25Index.docLengths[i] || 1;
        let score = 0;

        for (const term of queryTokens) {
            const freq = tf.get(term) || 0;
            if (freq === 0) {
                continue;
            }

            const df = bm25Index.docFreq.get(term) || 0;
            const idf = Math.log(1 + (N - df + 0.5) / (df + 0.5));
            const denom = freq + k1 * (1 - b + b * (docLen / bm25Index.avgDocLength));
            score += idf * ((freq * (k1 + 1)) / denom);
        }

        if (score > 0) {
            scored.push({ chunk, score });
        }
    }

    scored.sort((a, bScore) => bScore.score - a.score);
    return scored.slice(0, topK).map((item) => item.chunk);
}

/**
 * Build a Pinecone filter object when period or section filters are present.
 */
function buildPineconeFilter({ periods, sections }) {
    const filter = {};

    if (periods.length === 1) {
        filter.period = { $eq: periods[0] };
    } else if (periods.length > 1) {
        filter.period = { $in: periods };
    }

    if (sections.length === 1) {
        filter.section = { $eq: sections[0] };
    } else if (sections.length > 1) {
        filter.section = { $in: sections };
    }

    return Object.keys(filter).length > 0 ? filter : undefined;
}

/**
 * Retry transient/rate-limit errors cleanly for embedding, Pinecone, and rerank calls.
 */
async function retryTransient(fn, retries = 3) {
    let attempt = 0;
    while (true) {
        try {
            return await fn();
        } catch (error) {
            attempt += 1;
            const status = error?.status;
            const isRetryable =
                status === 429 ||
                status >= 500 ||
                /429|RESOURCE_EXHAUSTED|ECONNRESET|ETIMEDOUT|fetch failed/i.test(error?.message || '');

            if (!isRetryable || attempt > retries) {
                throw error;
            }
            await sleep(1200 * attempt);
        }
    }
}

/**
 * Create the hybrid retriever (Pinecone dense + local BM25 + RRF + bge-reranker-v2-m3 + thresholding).
 */
function createRetriever() {
    const bm25Index = loadBm25Index();
    const pinecone = new Pinecone({ apiKey: process.env.PINECONE_API_KEY });
    const namespaceIndex = pinecone.Index(process.env.PINECONE_INDEX_NAME).namespace(PINECONE_NAMESPACE);
    const embeddings = new GoogleGenerativeAIEmbeddings({
        apiKey: process.env.GEMINI_API_KEY,
        model: EMBEDDING_MODEL,
    });

    // Cache recent query vectors to avoid duplicate embedding calls within a session
    const embedCache = new Map();

    async function getQueryVector(text) {
        if (embedCache.has(text)) {
            return embedCache.get(text);
        }

        const vector = await retryTransient(() => embeddings.embedQuery(text));
        if (embedCache.size >= 100) {
            const firstKey = embedCache.keys().next().value;
            embedCache.delete(firstKey);
        }
        embedCache.set(text, vector);
        return vector;
    }

    /**
     * Run dense Pinecone + BM25 search for one (query, filter) pair and merge via RRF.
     */
    async function runHybridPass(queryText, filter, requireTable) {
        const queryVector = await getQueryVector(queryText);
        const pineconeFilter = buildPineconeFilter(filter);

        const pineconeParams = {
            topK: DENSE_TOP_K,
            vector: queryVector,
            includeMetadata: true,
        };
        if (pineconeFilter) {
            pineconeParams.filter = pineconeFilter;
        }

        const [denseRes, bm25Matches] = await Promise.all([
            retryTransient(() => namespaceIndex.query(pineconeParams)),
            Promise.resolve(searchBm25(bm25Index, queryText, filter, BM25_TOP_K)),
        ]);

        const fusedScores = new Map();
        const candidateById = new Map();

        const denseMatches = denseRes.matches || [];
        denseMatches.forEach((match, idx) => {
            const chunk = bm25Index.chunkById.get(match.id) || {
                id: match.id,
                text: match.metadata?.text || '',
                metadata: match.metadata || {},
            };
            if (!chunk.text) {
                return;
            }
            candidateById.set(chunk.id, chunk);
            fusedScores.set(chunk.id, (fusedScores.get(chunk.id) || 0) + 1 / (RRF_K + idx + 1));
        });

        bm25Matches.forEach((chunk, idx) => {
            candidateById.set(chunk.id, chunk);
            fusedScores.set(chunk.id, (fusedScores.get(chunk.id) || 0) + 1 / (RRF_K + idx + 1));
        });

        // Soft boost for tabular chunks when the query asks for numeric financial figures
        if (requireTable) {
            for (const [id, chunk] of candidateById.entries()) {
                if (chunk.metadata?.hasTable) {
                    fusedScores.set(id, (fusedScores.get(id) || 0) + 0.008);
                }
            }
        }

        return [...fusedScores.entries()]
            .sort((a, b) => b[1] - a[1])
            .map(([id, rrfScore]) => ({
                ...candidateById.get(id),
                rrfScore,
            }));
    }

    /**
     * Rerank fused candidates with Pinecone's cross-encoder and enforce score threshold + diversity.
     */
    async function rerankAndSelect(rerankQuery, candidates, targetPeriods) {
        if (candidates.length === 0) {
            return [];
        }

        // Balance candidates across requested periods BEFORE cross-encoder reranking so earlier periods don't starve later ones
        let pool = [];
        if (targetPeriods.length > 1) {
            const perPeriodLimit = Math.max(6, Math.ceil(MAX_CANDIDATES_TO_RERANK / targetPeriods.length));
            const pickedIds = new Set();
            for (const period of targetPeriods) {
                const group = candidates.filter((c) => c.metadata?.period === period).slice(0, perPeriodLimit);
                for (const item of group) {
                    pool.push(item);
                    pickedIds.add(item.id);
                }
            }
            for (const item of candidates) {
                if (pool.length >= MAX_CANDIDATES_TO_RERANK) break;
                if (!pickedIds.has(item.id)) {
                    pool.push(item);
                    pickedIds.add(item.id);
                }
            }
        } else {
            pool = candidates.slice(0, MAX_CANDIDATES_TO_RERANK);
        }
        const rerankRes = await retryTransient(() =>
            pinecone.inference.rerank(
                RERANK_MODEL,
                rerankQuery,
                pool.map((c) => ({ text: c.text })),
                {
                    topN: pool.length,
                    returnDocuments: false,
                    parameters: { truncate: 'END' },
                }
            )
        );

        const passed = (rerankRes.data || [])
            .filter((item) => item.score >= RERANK_SCORE_THRESHOLD)
            .map((item) => ({
                ...pool[item.index],
                rerankScore: item.score,
            }));

        if (passed.length === 0) {
            return [];
        }

        // Round-robin across requested periods so 3-4 period queries include top hit for every period first
        let selected = [];
        if (targetPeriods.length > 1) {
            const perPeriodBuckets = targetPeriods.map((period) =>
                passed.filter((c) => c.metadata?.period === period)
            );
            const seen = new Set();
            let depth = 0;

            while (selected.length < MAX_RETURNED_CHUNKS) {
                let added = false;
                for (const bucket of perPeriodBuckets) {
                    if (depth < bucket.length) {
                        const item = bucket[depth];
                        if (!seen.has(item.id)) {
                            selected.push(item);
                            seen.add(item.id);
                        }
                        added = true;
                        if (selected.length >= MAX_RETURNED_CHUNKS) break;
                    }
                }
                if (!added) break;
                depth += 1;
            }

            for (const item of passed) {
                if (selected.length >= MAX_RETURNED_CHUNKS) {
                    break;
                }
                if (!seen.has(item.id)) {
                    selected.push(item);
                    seen.add(item.id);
                }
            }
        } else {
            selected = passed.slice(0, MAX_RETURNED_CHUNKS);
        }

        // Enforce final context budget
        const budgeted = [];
        let totalChars = 0;
        for (const chunk of selected) {
            if (budgeted.length > 0 && totalChars + chunk.text.length > MAX_CONTEXT_CHARS) {
                continue;
            }
            budgeted.push(chunk);
            totalChars += chunk.text.length;
        }

        return budgeted;
    }

    /**
     * Execute hybrid retrieval across queries & periods, with automatic filter-relaxation fallback.
     */
    async function search({ queries, periods = [], sections = [], requireTable = false, userQuestion = '' }) {
        const cleanQueries = (Array.isArray(queries) ? queries : [queries])
            .map((q) => String(q || '').trim())
            .filter(Boolean)
            .slice(0, 4);

        if (cleanQueries.length === 0) {
            return { results: [], usedFilter: null, fallbackUsed: false };
        }

        const filter = normalizeFilters({ periods, sections, requireTable });
        const balancePeriods =
            filter.periods.length > 0 ? filter.periods : inferPeriodsFromQueries(cleanQueries);
        // Always rerank using the LLM-rewritten standalone queries so pronoun follow-ups score accurately
        const rerankQuery = cleanQueries.join(' ') || userQuestion;

        async function executePasses(activeFilter) {
            const tasks = [];

            // For multi-period comparisons, run balanced per-period retrieval
            if (activeFilter.periods.length > 1) {
                for (const period of activeFilter.periods) {
                    const shortYear = period.slice(-2);
                    const periodQueries = cleanQueries.filter(
                        (q) =>
                            q.toUpperCase().includes(period) ||
                            new RegExp(`\\b(?:20)?${shortYear}\\b`).test(q)
                    );
                    const queriesToRun = periodQueries.length > 0 ? periodQueries : cleanQueries.slice(0, 2);

                    for (const q of queriesToRun) {
                        tasks.push(
                            runHybridPass(
                                q,
                                { periods: [period], sections: activeFilter.sections },
                                activeFilter.requireTable
                            )
                        );
                    }
                }
            } else {
                for (const q of cleanQueries) {
                    tasks.push(runHybridPass(q, activeFilter, activeFilter.requireTable));
                }
            }

            const passLists = await Promise.all(tasks);
            const merged = new Map();

            for (const list of passLists) {
                for (const item of list) {
                    const existing = merged.get(item.id);
                    if (!existing || item.rrfScore > existing.rrfScore) {
                        merged.set(item.id, item);
                    }
                }
            }

            const sortedCandidates = [...merged.values()].sort((a, b) => b.rrfScore - a.rrfScore);
            return rerankAndSelect(rerankQuery, sortedCandidates, balancePeriods);
        }

        let results = await executePasses(filter);
        let usedFilter = filter;
        let fallbackUsed = false;

        // Fallback 1: relax strict section filter while keeping explicit period filter
        if (results.length === 0 && filter.sections.length > 0) {
            const relaxedSectionFilter = { ...filter, sections: [] };
            results = await executePasses(relaxedSectionFilter);
            usedFilter = relaxedSectionFilter;
            fallbackUsed = true;
        }

        // Fallback 2: if still empty and period filter was applied, fall back to general search
        if (results.length === 0 && filter.periods.length > 0) {
            const generalFilter = { periods: [], sections: [], requireTable: filter.requireTable };
            results = await executePasses(generalFilter);
            usedFilter = generalFilter;
            fallbackUsed = true;
        }

        return { results, usedFilter, fallbackUsed };
    }

    return { search };
}

export {
    VALID_PERIODS,
    VALID_SECTIONS,
    RERANK_SCORE_THRESHOLD,
    normalizePeriodTag,
    inferPeriodsFromQueries,
    normalizeFilters,
    createRetriever,
};
