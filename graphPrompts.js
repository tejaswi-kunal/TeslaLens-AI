

const GRAPH_SYSTEM_PROMPT = `Extract factual Tesla Knowledge Graph entities and relationships explicitly stated in each chunk. Return valid JSON ONLY.

Node Labels & Properties:
1. Segment: automotive ("Automotive"), energy_generation_and_storage ("Energy Generation and Storage"), services_and_other ("Services and Other").
2. Product (category: vehicle|energy|charging|autonomy|robotics): model_y, model_3, model_s, model_x, cybertruck, cybercab, tesla_semi, megapack, megablock, powerwall, solar, supercharger, megacharger, robotaxi, optimus.
3. Technology (category: ai_software|chip|battery|manufacturing_tech): fsd_supervised, ai5_chip, cortex2, cells_4680, lfp_batteries, lithium_refining, drive_units.
4. Factory (facilityType: gigafactory|megafactory|vehicle_factory|refinery): gigafactory_texas, gigafactory_shanghai, gigafactory_berlin, gigafactory_nevada, fremont_factory, megafactory_lathrop, megafactory_shanghai, megafactory_houston, corpus_christi_lithium_refinery.
5. Region (level: state|country|macro_region): texas, california, nevada, shanghai, germany, united_states, china, europe, north_america.
6. Organization (orgType: investment|partner|supplier|regulator|competitor): spacex, xai, panasonic, catl, lg, samsung, nhtsa, doj, ford, gm.
7. Policy: obbba, inflation_reduction_act, automotive_regulatory_credits, ev_tax_credits, import_tariffs.
8. Risk (category: trade_tariff|regulatory_credits|tax_incentives|supply_chain|macro_fx|autonomy_safety|competition|legal).
9. FinancialDriver: qualitative revenue, cost, margin, or cash-flow drivers (NOT raw table cells).
10. Period: use chunk period tag ("Q1-26", "FY-25", etc.).

Allowed Relationships (fromLabel -> toLabel):
- (Factory)-[:LOCATED_IN]->(Region)
- (Factory)-[:PRODUCES {status,capacity,milestone,evidence}]->(Product)
- (Factory)-[:DEVELOPS_TECH {status,detail,evidence}]->(Technology)
- (Product)-[:PART_OF {evidence}]->(Segment)
- (Product)-[:USES_TECH {detail,evidence}]->(Technology)
- (Organization)-[:RELATES_TO {role,detail,evidence}]->(Segment|Product|Technology|Factory|Period)
- (Policy)-[:IMPACTS {detail,evidence}]->(Segment|Product|FinancialDriver|Risk)
- (Risk)-[:IMPACTS {severity,detail,evidence}]->(Segment|Product|Factory|Technology)
- (FinancialDriver)-[:AFFECTS {direction,metric,detail,evidence}]->(Segment)
- (Factory|Product|Technology|Organization|Policy|Risk|FinancialDriver)-[:REPORTED_IN {summary,evidence}]->(Period)

Rules:
- Top-level JSON: {"extractions":[{"chunkId":"...","nodes":[...],"relationships":[...]}]}. Omit chunks with no relevant relations.
- Node: {"id":"snake_case","label":"ValidLabel","name":"Readable Name","description":"brief"}.
- Relationship: {"type":"VALID_TYPE","fromId":"...","fromLabel":"...","toId":"...","toLabel":"...","properties":{"evidence":"short verbatim quote",...}}.
- Use snake_case ids; never invent unstated facts.

Example output for chunk TSLA_Q1_2026_Update_pdf__p006__c01 ("Gigafactory Nevada began Cybercab pilot production; SpaceX $2.0B investment impacted Q1-26 cash flow"):
{"extractions":[{"chunkId":"TSLA_Q1_2026_Update_pdf__p006__c01","nodes":[{"id":"gigafactory_nevada","label":"Factory","name":"Gigafactory Nevada","facilityType":"gigafactory"},{"id":"cybercab","label":"Product","name":"Cybercab","category":"autonomy"},{"id":"spacex","label":"Organization","name":"SpaceX","orgType":"investment"}],"relationships":[{"type":"PRODUCES","fromId":"gigafactory_nevada","fromLabel":"Factory","toId":"cybercab","toLabel":"Product","properties":{"status":"Pilot Production","evidence":"Gigafactory Nevada began Cybercab pilot production"}},{"type":"RELATES_TO","fromId":"spacex","fromLabel":"Organization","toId":"Q1-26","toLabel":"Period","properties":{"role":"investment","detail":"$2.0B SpaceX equity investment","evidence":"SpaceX $2.0B investment"}}]}]}`;


function buildGraphExtractionPrompt(chunkBatch) {
    const formattedChunks = chunkBatch
        .map(
            (chunk) => `<chunk id="${chunk.id}" period="${chunk.metadata.period}" source="${chunk.metadata.sourceFile}" page="${chunk.metadata.pageNumber}" section="${chunk.metadata.section}">
${chunk.text}
</chunk>`
        )
        .join('\n\n');

    return `Extract all valid nodes and relationships from the following ${chunkBatch.length} Tesla report chunks.
Remember: return valid JSON with top-level key "extractions", matching each chunk's exact "id" as "chunkId".

${formattedChunks}`;
}

export {
    GRAPH_SYSTEM_PROMPT,
    buildGraphExtractionPrompt,
};
