const VALID_NODE_LABELS = new Set([
    'Segment',
    'Product',
    'Technology',
    'Factory',
    'Region',
    'Organization',
    'Policy',
    'Risk',
    'FinancialDriver',
    'Period',
]);

const VALID_REL_TYPES = new Set([
    'LOCATED_IN',
    'PRODUCES',
    'DEVELOPS_TECH',
    'PART_OF',
    'USES_TECH',
    'RELATES_TO',
    'IMPACTS',
    'AFFECTS',
    'REPORTED_IN',
]);

// Whitelist of allowed (fromLabel -> toLabel) combinations per relationship type
const REL_ENDPOINT_RULES = {
    LOCATED_IN: { from: ['Factory'], to: ['Region'] },
    PRODUCES: { from: ['Factory'], to: ['Product'] },
    DEVELOPS_TECH: { from: ['Factory'], to: ['Technology'] },
    PART_OF: { from: ['Product'], to: ['Segment'] },
    USES_TECH: { from: ['Product'], to: ['Technology'] },
    RELATES_TO: { from: ['Organization'], to: ['Segment', 'Product', 'Technology', 'Factory', 'Period'] },
    IMPACTS: { from: ['Policy', 'Risk'], to: ['Segment', 'Product', 'Factory', 'Technology', 'FinancialDriver', 'Risk'] },
    AFFECTS: { from: ['FinancialDriver'], to: ['Segment'] },
    REPORTED_IN: {
        from: ['Factory', 'Product', 'Technology', 'Organization', 'Policy', 'Risk', 'FinancialDriver'],
        to: ['Period'],
    },
};

// Canonical entity dictionary preventing duplicate nodes from naming variations across 8 PDFs
const CANONICAL_ENTITIES = [
    // Segments
    { id: 'automotive', label: 'Segment', name: 'Automotive', aliases: ['automotive', 'automotive segment', 'auto', 'automotive revenues', 'automotive sales'] },
    { id: 'energy_generation_and_storage', label: 'Segment', name: 'Energy Generation and Storage', aliases: ['energy generation and storage', 'energy storage', 'energy', 'energy generation & storage', 'energy business'] },
    { id: 'services_and_other', label: 'Segment', name: 'Services and Other', aliases: ['services and other', 'services & other', 'services', 'services segment'] },

    // Products
    { id: 'model_y', label: 'Product', name: 'Model Y', category: 'vehicle', aliases: ['model y', 'new model y'] },
    { id: 'model_3', label: 'Product', name: 'Model 3', category: 'vehicle', aliases: ['model 3'] },
    { id: 'model_s', label: 'Product', name: 'Model S', category: 'vehicle', aliases: ['model s'] },
    { id: 'model_x', label: 'Product', name: 'Model X', category: 'vehicle', aliases: ['model x'] },
    { id: 'cybertruck', label: 'Product', name: 'Cybertruck', category: 'vehicle', aliases: ['cybertruck'] },
    { id: 'cybercab', label: 'Product', name: 'Cybercab', category: 'autonomy', aliases: ['cybercab'] },
    { id: 'tesla_semi', label: 'Product', name: 'Tesla Semi', category: 'vehicle', aliases: ['tesla semi', 'semi', 'semi truck'] },
    { id: 'megapack', label: 'Product', name: 'Megapack', category: 'energy', aliases: ['megapack', 'megapack 2', 'megapack 3'] },
    { id: 'megablock', label: 'Product', name: 'Megablock', category: 'energy', aliases: ['megablock'] },
    { id: 'powerwall', label: 'Product', name: 'Powerwall', category: 'energy', aliases: ['powerwall', 'powerwall 3'] },
    { id: 'solar', label: 'Product', name: 'Solar', category: 'energy', aliases: ['solar', 'solar roof', 'solar retrofit'] },
    { id: 'supercharger', label: 'Product', name: 'Supercharger', category: 'charging', aliases: ['supercharger', 'supercharger network', 'supercharging'] },
    { id: 'megacharger', label: 'Product', name: 'Megacharger', category: 'charging', aliases: ['megacharger', 'megacharger network'] },
    { id: 'robotaxi', label: 'Product', name: 'Robotaxi', category: 'autonomy', aliases: ['robotaxi', 'robotaxi service'] },
    { id: 'optimus', label: 'Product', name: 'Optimus', category: 'robotics', aliases: ['optimus', 'optimus humanoid robot'] },

    // Technologies
    { id: 'fsd_supervised', label: 'Technology', name: 'FSD (Supervised)', category: 'ai_software', aliases: ['fsd', 'fsd supervised', 'fsd (supervised)', 'full self-driving', 'full self-driving (supervised)', 'fsd unsupervised'] },
    { id: 'ai5_chip', label: 'Technology', name: 'AI5 Chip', category: 'chip', aliases: ['ai5', 'ai5 chip', 'ai4', 'hw4'] },
    { id: 'cortex2', label: 'Technology', name: 'Cortex2 / AI Training', category: 'ai_software', aliases: ['cortex', 'cortex2', 'ai training', 'dojo'] },
    { id: 'cells_4680', label: 'Technology', name: '4680 Cells', category: 'battery', aliases: ['4680', '4680 cells', '4680 battery'] },
    { id: 'lfp_batteries', label: 'Technology', name: 'LFP Batteries', category: 'battery', aliases: ['lfp', 'lfp batteries', 'lithium iron phosphate'] },
    { id: 'lithium_refining', label: 'Technology', name: 'Lithium Refining', category: 'battery', aliases: ['lithium', 'lithium refining', 'lithium hydroxide'] },
    { id: 'drive_units', label: 'Technology', name: 'Drive Units', category: 'manufacturing_tech', aliases: ['drive unit', 'drive units'] },

    // Factories
    { id: 'gigafactory_texas', label: 'Factory', name: 'Gigafactory Texas', facilityType: 'gigafactory', aliases: ['gigafactory texas', 'giga texas', 'gftx', 'austin factory', 'texas factory'] },
    { id: 'gigafactory_shanghai', label: 'Factory', name: 'Gigafactory Shanghai', facilityType: 'gigafactory', aliases: ['gigafactory shanghai', 'giga shanghai', 'shanghai factory'] },
    { id: 'gigafactory_berlin', label: 'Factory', name: 'Gigafactory Berlin-Brandenburg', facilityType: 'gigafactory', aliases: ['gigafactory berlin', 'gigafactory berlin-brandenburg', 'gigafactory berlin – brandenburg', 'giga berlin', 'berlin factory'] },
    { id: 'gigafactory_nevada', label: 'Factory', name: 'Gigafactory Nevada', facilityType: 'gigafactory', aliases: ['gigafactory nevada', 'giga nevada', 'nevada factory', 'semi factory'] },
    { id: 'fremont_factory', label: 'Factory', name: 'Fremont Factory', facilityType: 'vehicle_factory', aliases: ['fremont', 'fremont factory', 'california factory'] },
    { id: 'megafactory_lathrop', label: 'Factory', name: 'Megafactory Lathrop', facilityType: 'megafactory', aliases: ['megafactory lathrop', 'lathrop', 'lathrop megafactory'] },
    { id: 'megafactory_shanghai', label: 'Factory', name: 'Megafactory Shanghai', facilityType: 'megafactory', aliases: ['megafactory shanghai', 'shanghai megafactory'] },
    { id: 'megafactory_houston', label: 'Factory', name: 'Megafactory Houston', facilityType: 'megafactory', aliases: ['megafactory houston', 'houston megafactory', 'megafactory texas'] },
    { id: 'corpus_christi_lithium_refinery', label: 'Factory', name: 'Corpus Christi Lithium Refinery', facilityType: 'refinery', aliases: ['corpus christi lithium refinery', 'lithium refinery', 'corpus christi'] },

    // Regions
    { id: 'texas', label: 'Region', name: 'Texas', level: 'state', aliases: ['texas', 'tx', 'austin'] },
    { id: 'california', label: 'Region', name: 'California', level: 'state', aliases: ['california', 'ca'] },
    { id: 'nevada', label: 'Region', name: 'Nevada', level: 'state', aliases: ['nevada', 'nv'] },
    { id: 'shanghai', label: 'Region', name: 'Shanghai', level: 'state', aliases: ['shanghai'] },
    { id: 'china', label: 'Region', name: 'China', level: 'country', aliases: ['china'] },
    { id: 'united_states', label: 'Region', name: 'United States', level: 'country', aliases: ['united states', 'u.s.', 'us'] },
    { id: 'germany', label: 'Region', name: 'Germany', level: 'country', aliases: ['germany', 'berlin', 'berlin-brandenburg'] },
    { id: 'europe', label: 'Region', name: 'Europe', level: 'macro_region', aliases: ['europe', 'emea'] },
    { id: 'north_america', label: 'Region', name: 'North America', level: 'macro_region', aliases: ['north america'] },

    // Organizations
    { id: 'spacex', label: 'Organization', name: 'SpaceX', orgType: 'investment', aliases: ['spacex'] },
    { id: 'xai', label: 'Organization', name: 'xAI', orgType: 'partner', aliases: ['xai'] },
    { id: 'panasonic', label: 'Organization', name: 'Panasonic', orgType: 'supplier', aliases: ['panasonic'] },
    { id: 'catl', label: 'Organization', name: 'CATL', orgType: 'supplier', aliases: ['catl'] },
    { id: 'lg', label: 'Organization', name: 'LG', orgType: 'supplier', aliases: ['lg', 'lg energy solution'] },
    { id: 'samsung', label: 'Organization', name: 'Samsung', orgType: 'supplier', aliases: ['samsung'] },
    { id: 'nhtsa', label: 'Organization', name: 'NHTSA', orgType: 'regulator', aliases: ['nhtsa'] },
    { id: 'doj', label: 'Organization', name: 'DOJ', orgType: 'regulator', aliases: ['doj', 'department of justice'] },
    { id: 'ford', label: 'Organization', name: 'Ford', orgType: 'partner', aliases: ['ford'] },
    { id: 'gm', label: 'Organization', name: 'GM', orgType: 'partner', aliases: ['gm', 'general motors'] },

    // Policies
    { id: 'obbba', label: 'Policy', name: 'OBBBA', aliases: ['obbba', 'one big beautiful bill act'] },
    { id: 'inflation_reduction_act', label: 'Policy', name: 'Inflation Reduction Act (IRA)', aliases: ['ira', 'inflation reduction act'] },
    { id: 'automotive_regulatory_credits', label: 'Policy', name: 'Automotive Regulatory Credits', aliases: ['regulatory credits', 'automotive regulatory credits', 'zev credits'] },
    { id: 'ev_tax_credits', label: 'Policy', name: 'EV Tax Credits', aliases: ['ev tax credits', 'consumer tax credits', 'tax credits'] },
    { id: 'import_tariffs', label: 'Policy', name: 'Import Tariffs', aliases: ['tariffs', 'import tariffs', 'u.s. trade policy'] },
];

const ALIAS_LOOKUP = new Map();
for (const entity of CANONICAL_ENTITIES) {
    ALIAS_LOOKUP.set(`${entity.label}:${entity.id}`, entity);
    ALIAS_LOOKUP.set(`${entity.label}:${entity.name.toLowerCase()}`, entity);
    for (const alias of entity.aliases) {
        ALIAS_LOOKUP.set(`${entity.label}:${alias.toLowerCase()}`, entity);
    }
}

function slugify(value) {
    return String(value || '')
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, '_')
        .replace(/^_+|_+$/g, '')
        .slice(0, 64);
}

/**
 * Canonicalize an extracted node against known Tesla entities while preserving valid metadata.
 */
function canonicalizeNode(rawNode, chunkMeta) {
    if (!rawNode || typeof rawNode !== 'object') {
        return null;
    }

    const label = String(rawNode.label || '').trim();
    if (!VALID_NODE_LABELS.has(label)) {
        return null;
    }

    if (label === 'Period') {
        const periodId = String(rawNode.id || rawNode.name || chunkMeta.period).trim().toUpperCase();
        const match = periodId.match(/^(Q[1-4]|FY)-(\d{2})$/);
        const id = match ? periodId : chunkMeta.period;
        const quarter = match ? match[1] : chunkMeta.quarter;
        const fiscalYear = match ? Number(`20${match[2]}`) : chunkMeta.fiscalYear;
        return {
            id,
            label: 'Period',
            props: { id, name: id, quarter, fiscalYear },
        };
    }

    const rawName = String(rawNode.name || rawNode.id || '').trim();
    const rawId = String(rawNode.id || rawName).trim();
    if (!rawName && !rawId) {
        return null;
    }

    const canonical =
        ALIAS_LOOKUP.get(`${label}:${rawId.toLowerCase()}`) ||
        ALIAS_LOOKUP.get(`${label}:${rawName.toLowerCase()}`);

    const id = canonical ? canonical.id : slugify(rawId || rawName);
    if (!id) {
        return null;
    }

    const props = {
        id,
        name: canonical ? canonical.name : rawName.slice(0, 120),
    };

    if (rawNode.description) {
        props.description = String(rawNode.description).trim().slice(0, 300);
    }
    if (canonical?.category || rawNode.category) {
        props.category = String(canonical?.category || rawNode.category).trim().slice(0, 40);
    }
    if (canonical?.facilityType || rawNode.facilityType) {
        props.facilityType = String(canonical?.facilityType || rawNode.facilityType).trim().slice(0, 40);
    }
    if (canonical?.orgType || rawNode.orgType) {
        props.orgType = String(canonical?.orgType || rawNode.orgType).trim().slice(0, 40);
    }
    if (canonical?.level || rawNode.level) {
        props.level = String(canonical?.level || rawNode.level).trim().slice(0, 40);
    }

    return { id, label, props };
}

/**
 * Validate and normalize an LLM extraction payload against the chunk metadata and ontology rules.
 */
function validateAndNormalizeExtractions(rawPayload, chunkById) {
    const extractions = Array.isArray(rawPayload?.extractions) ? rawPayload.extractions : [];
    const normalizedNodes = [];
    const normalizedRels = [];

    for (const item of extractions) {
        const chunk = chunkById.get(item?.chunkId);
        if (!chunk) {
            continue;
        }

        const chunkMeta = chunk.metadata;
        const localNodeMap = new Map();

        // Always ensure the chunk's Period node exists cleanly
        const periodNode = canonicalizeNode({ id: chunkMeta.period, label: 'Period' }, chunkMeta);
        localNodeMap.set(`Period:${periodNode.id}`, periodNode);
        normalizedNodes.push(periodNode);

        // Map raw extracted node IDs -> canonical { id, label }
        const rawToCanonical = new Map();

        for (const rawNode of Array.isArray(item.nodes) ? item.nodes : []) {
            const norm = canonicalizeNode(rawNode, chunkMeta);
            if (!norm) {
                continue;
            }
            const key = `${norm.label}:${norm.id}`;
            localNodeMap.set(key, norm);
            normalizedNodes.push(norm);

            if (rawNode.id) {
                rawToCanonical.set(`${norm.label}:${String(rawNode.id).trim().toLowerCase()}`, norm);
            }
            if (rawNode.name) {
                rawToCanonical.set(`${norm.label}:${String(rawNode.name).trim().toLowerCase()}`, norm);
            }
        }

        for (const rawRel of Array.isArray(item.relationships) ? item.relationships : []) {
            const type = String(rawRel?.type || '').trim().toUpperCase();
            if (!VALID_REL_TYPES.has(type)) {
                continue;
            }

            const rule = REL_ENDPOINT_RULES[type];
            const fromLabel = String(rawRel.fromLabel || '').trim();
            const toLabel = String(rawRel.toLabel || '').trim();

            if (!rule.from.includes(fromLabel) || !rule.to.includes(toLabel)) {
                continue;
            }

            const fromKey = `${fromLabel}:${String(rawRel.fromId || '').trim().toLowerCase()}`;
            const toKey = `${toLabel}:${String(rawRel.toId || '').trim().toLowerCase()}`;

            const fromNode =
                rawToCanonical.get(fromKey) ||
                canonicalizeNode({ id: rawRel.fromId, label: fromLabel, name: rawRel.fromId }, chunkMeta);
            const toNode =
                rawToCanonical.get(toKey) ||
                canonicalizeNode({ id: rawRel.toId, label: toLabel, name: rawRel.toId }, chunkMeta);

            if (!fromNode || !toNode) {
                continue;
            }

            if (!localNodeMap.has(`${fromNode.label}:${fromNode.id}`)) {
                localNodeMap.set(`${fromNode.label}:${fromNode.id}`, fromNode);
                normalizedNodes.push(fromNode);
            }
            if (!localNodeMap.has(`${toNode.label}:${toNode.id}`)) {
                localNodeMap.set(`${toNode.label}:${toNode.id}`, toNode);
                normalizedNodes.push(toNode);
            }

            const rawProps = rawRel.properties && typeof rawRel.properties === 'object' ? rawRel.properties : {};
            const props = {
                chunkId: chunk.id,
                period: chunkMeta.period,
                sourceFile: chunkMeta.sourceFile,
                pageNumber: chunkMeta.pageNumber,
            };

            const optionalFields = ['status', 'capacity', 'milestone', 'detail', 'role', 'severity', 'direction', 'metric', 'summary', 'description', 'evidence'];
            for (const field of optionalFields) {
                if (rawProps[field] !== undefined && rawProps[field] !== null && String(rawProps[field]).trim() !== '') {
                    props[field] = String(rawProps[field]).trim().slice(0, 320);
                }
            }

            normalizedRels.push({
                type,
                fromLabel: fromNode.label,
                fromId: fromNode.id,
                toLabel: toNode.label,
                toId: toNode.id,
                props,
            });
        }
    }

    return { nodes: normalizedNodes, relationships: normalizedRels };
}

export {
    VALID_NODE_LABELS,
    VALID_REL_TYPES,
    REL_ENDPOINT_RULES,
    canonicalizeNode,
    validateAndNormalizeExtractions,
};
