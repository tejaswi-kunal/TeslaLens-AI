import path from 'path';
import { fileURLToPath } from 'url';
import * as dotenv from 'dotenv';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
dotenv.config({ path: path.join(__dirname, '.env') });

const PATHS = {
    rootDir: __dirname,
    docsDir: path.join(__dirname, 'docs'),
    dataDir: path.join(__dirname, 'data'),
    chunksPath: path.join(__dirname, 'data', 'chunks.json'),
    checkpointPath: path.join(__dirname, 'data', 'indexed_ids.json'),
    graphExtractedPath: path.join(__dirname, 'data', 'graph_extracted.json'),
};

const PINECONE_NAMESPACE = process.env.PINECONE_NAMESPACE || 'tesla-advanced-v2';
const EMBEDDING_MODEL = 'gemini-embedding-001';
const GROQ_MODEL = process.env.GROQ_MODEL || 'openai/gpt-oss-120b';
const GROQ_ROUTER_MODEL = process.env.GROQ_ROUTER_MODEL || 'openai/gpt-oss-20b';
const GROQ_GRAPH_MODELS = (process.env.GROQ_GRAPH_MODELS || 'qwen/qwen3.8-27b,openai/gpt-oss-20b,openai/gpt-oss-120b')
    .split(',')
    .map((m) => m.trim())
    .filter(Boolean);
const NEO4J_DATABASE = process.env.NEO4J_DATABASE || 'neo4j';


function validateEnv(requiredKeys) {
    const missingKeys = requiredKeys.filter((key) => !process.env[key]?.trim());

    if (missingKeys.length > 0) {
        throw new Error(`Missing required environment variables in .env: ${missingKeys.join(', ')}`);
    }
}

export {
    PATHS,
    PINECONE_NAMESPACE,
    EMBEDDING_MODEL,
    GROQ_MODEL,
    GROQ_ROUTER_MODEL,
    GROQ_GRAPH_MODELS,
    NEO4J_DATABASE,
    validateEnv,
};
