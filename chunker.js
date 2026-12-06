import crypto from 'crypto';

const MAX_SLIDE_CHUNK_CHARS = 2200;
const MAX_SLIDE_SPLIT_CHARS = 1500;
const MAX_10K_CHUNK_CHARS = 1400;
const MIN_CHUNK_CHARS = 120;

const SECTION_RULES = [
    {
        section: 'financial_statements',
        pattern: /\b(financial statements|consolidated statements|balance sheet|cash flows|reconciliation of gaap|item 8\.|notes to consolidated)\b/i,
    },
    {
        section: 'financial_summary',
        pattern: /\b(financial summary|summary highlights|gross margin|operating income|operating expenses|total revenues?|item 7\.|results of operations)\b/i,
    },
    {
        section: 'outlook',
        pattern: /\b(outlook|guidance|liquidity and capital resources|capital expenditures?)\b/i,
    },
    {
        section: 'ai_autonomy',
        pattern: /\b(ai\s*&\s*software|fsd|full self-driving|robotaxi|cybercab|optimus|ai5|dojo|neural)\b/i,
    },
    {
        section: 'energy_storage',
        pattern: /\b(energy generation|energy storage|megapack|powerwall|megafactory|solar)\b/i,
    },
    {
        section: 'manufacturing',
        pattern: /\b(manufacturing|hardware|gigafactory|megacharger|4680|production|vehicle production)\b/i,
    },
    {
        section: 'services',
        pattern: /\b(services\s*&\s*other|services and other|supercharg|used vehicle|insurance|after-sales)\b/i,
    },
    {
        section: 'automotive',
        pattern: /\b(automotive|vehicle deliveries|model [3syx]|cybertruck|tesla semi|regulatory credits|leasing)\b/i,
    },
    {
        section: 'risk_factors',
        pattern: /\b(item 1a\.|risk factors|legal proceedings|item 3\.|quantitative and qualitative disclosures about market risk|item 7a\.)\b/i,
    },
    {
        section: 'business_overview',
        pattern: /\b(item 1\.|business|properties|item 2\.|executive officers|cybersecurity|item 1c\.)\b/i,
    },
];

/**
 * Collapse wide-tracked PDF titles like "F I N A N C I A L \tS U M M A R Y" into "FINANCIAL SUMMARY"
 * without altering normal prose lines.
 */
function collapseWideTrackedLine(line) {
    const tokens = line.trim().split(/[ \t]+/).filter(Boolean);
    if (tokens.length < 4) {
        return line;
    }

    const singleCharCount = tokens.filter((token) => /^[A-Za-z0-9]$/.test(token)).length;
    if (singleCharCount / tokens.length < 0.6) {
        return line;
    }

    // Group consecutive single-char tokens separated by single spaces while preserving multi-space word breaks
    const segments = line.trim().split(/(?:\t| {2,})+/);
    const collapsed = segments.map((segment) => {
        const subTokens = segment.trim().split(/ +/);
        const allSingle = subTokens.length >= 2 && subTokens.every((t) => /^[A-Za-z0-9]$/.test(t));
        if (allSingle) {
            return subTokens.join('');
        }
        // Handle single-space separated word groups like "G I G A F A C T O R Y"
        return segment.replace(/\b([A-Za-z0-9])(?:\s+([A-Za-z0-9])){2,}\b/g, (match) =>
            match.replace(/\s+/g, '')
        );
    });

    return collapsed.join(' ').replace(/\s{2,}/g, ' ').trim();
}

/**
 * Normalize raw PDF page text while preserving line and paragraph breaks.
 */
function normalizePdfText(rawText) {
    if (!rawText) {
        return '';
    }

    const lines = rawText
        .replace(/\r\n/g, '\n')
        .split('\n')
        .map((line) => collapseWideTrackedLine(line).replace(/[ \t]+$/g, ''));

    return lines
        .join('\n')
        .replace(/\n{3,}/g, '\n\n')
        .trim();
}

/**
 * Build a standardized period tag like "Q1-26" or "FY-25" for explicit metadata filtering.
 */
function formatPeriodTag(quarter, fiscalYear) {
    const shortYear = String(fiscalYear).slice(-2);
    return `${quarter}-${shortYear}`;
}

/**
 * Construct uniform document-level metadata object.
 */
function createDocMeta(sourceFile, docType, fiscalYear, quarter, docTitle) {
    return {
        sourceFile,
        docType,
        fiscalYear,
        quarter,
        period: formatPeriodTag(quarter, fiscalYear),
        docTitle,
    };
}

/**
 * Infer document-level metadata (docType, fiscalYear, quarter, period, docTitle) from filename and cover text.
 */
function parseDocumentMetadata(fileName, pages) {
    const quarterlyMatch = fileName.match(/Q([1-4])[-_ ]?(20\d{2})/i);
    if (quarterlyMatch) {
        const quarter = `Q${quarterlyMatch[1]}`;
        const fiscalYear = Number(quarterlyMatch[2]);
        return createDocMeta(
            fileName,
            'quarterly-update',
            fiscalYear,
            quarter,
            `Tesla ${quarter} ${fiscalYear} Update`
        );
    }

    const coverText = normalizePdfText(
        pages.slice(0, 3).map((page) => page.pageContent || '').join('\n')
    );

    const yearMatch =
        coverText.match(/December 31,\s*(20\d{2})/i) ||
        coverText.match(/ended.*?(20\d{2})/i) ||
        fileName.match(/(20\d{2})/);

    const fiscalYear = yearMatch ? Number(yearMatch[1]) : 2025;

    if (/FORM 10-K/i.test(coverText)) {
        return createDocMeta(fileName, '10-K', fiscalYear, 'FY', `Tesla FY${fiscalYear} Form 10-K`);
    }

    if (/FORM 10-Q/i.test(coverText)) {
        const qMatch = coverText.match(/\bQ([1-4])\b/i) || fileName.match(/Q([1-4])/i);
        const quarter = qMatch ? `Q${qMatch[1]}` : 'Q1';
        return createDocMeta(fileName, '10-Q', fiscalYear, quarter, `Tesla ${quarter} ${fiscalYear} Form 10-Q`);
    }

    if (/IMPACT REPORT/i.test(coverText) || /impact/i.test(fileName)) {
        return createDocMeta(fileName, 'impact-report', fiscalYear, 'FY', `Tesla ${fiscalYear} Impact Report`);
    }

    return createDocMeta(fileName, 'report', fiscalYear, 'FY', fileName.replace(/\.pdf$/i, ''));
}

/**
 * Detect whether a text block contains structured tables (numeric or multi-column tab-separated).
 */
function detectHasTable(text) {
    const lines = text.split('\n').filter((line) => line.trim().length > 0);
    let tableRowCount = 0;

    for (const line of lines) {
        const numericTokens = line.match(/\$?\(?[\d,]+(?:\.\d+)?%?\)?/g) || [];
        const tabCols = line.split('\t').length;
        if ((numericTokens.length >= 3 && /\t| {2,}/.test(line)) || tabCols >= 4) {
            tableRowCount += 1;
        }
    }

    return tableRowCount >= 2;
}

/**
 * Determine whether a line looks like a structural heading or 10-K Item header.
 */
function isHeadingLine(line) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.length > 110) {
        return false;
    }

    if (/^(page|index|table of contents)$/i.test(trimmed) || /\t\d{1,3}$/.test(trimmed)) {
        return false;
    }

    if (/^(PART\s+[IVX]+|ITEM\s+\d+[A-Z]?\.)/i.test(trimmed)) {
        return true;
    }

    // Short title-like or ALL-CAPS headings without ending sentence punctuation
    const noTerminalPeriod = !/[.!?:]$/.test(trimmed);
    const words = trimmed.split(/\s+/);
    const mostlyUpperOrTitle =
        (trimmed === trimmed.toUpperCase() && /[A-Z]{3,}/.test(trimmed)) ||
        (words.length <= 10 && words.filter((w) => /^[A-Z]/.test(w)).length >= Math.ceil(words.length * 0.7));

    return noTerminalPeriod && words.length >= 1 && words.length <= 12 && mostlyUpperOrTitle && !/^\d+$/.test(trimmed);
}

/**
 * Map top-level SEC Form 10-K / 10-Q Item headers to canonical sections.
 */
function mapItemToSection(heading) {
    const match = (heading || '').match(/^ITEM\s+(\d+[A-Z]?)\./i);
    if (!match) {
        return null;
    }

    const item = match[1].toUpperCase();
    if (item === '1A' || item === '1C' || item === '3' || item === '7A') {
        return 'risk_factors';
    }
    if (item === '7') {
        return 'financial_summary';
    }
    if (item === '8') {
        return 'financial_statements';
    }
    return 'business_overview';
}

/**
 * Classify a text block into a canonical section, prioritizing heading over body text.
 */
function classifySection(heading, text, fallbackSection = 'general', lockedSection = null) {
    if (lockedSection) {
        return lockedSection;
    }

    // 1. Check heading first so e.g. "MANUFACTURING & HARDWARE" isn't overridden by a body word
    if (heading) {
        for (const rule of SECTION_RULES) {
            if (rule.pattern.test(heading)) {
                return rule.section;
            }
        }
    }

    // 2. Fall back to body snippet if heading is generic
    const snippet = text.slice(0, 700);
    for (const rule of SECTION_RULES) {
        if (rule.pattern.test(snippet)) {
            return rule.section;
        }
    }

    return fallbackSection;
}

/**
 * Detect whether a page is just a table-of-contents or bare page number without substantive content.
 */
function isLowValuePage(cleanText, pageNumber) {
    const withoutPageNum = cleanText
        .replace(new RegExp(`(^|\\n)${pageNumber}(\\n|$)`, 'g'), '')
        .trim();

    if (withoutPageNum.length < 40) {
        return true;
    }

    // Skip pure TOC index pages in 10-K / quarterly decks
    const lines = withoutPageNum.split('\n').filter(Boolean);
    const pageNumTrailingLines = lines.filter((l) => /\t\d{1,3}$/.test(l.trim())).length;
    if (lines.length >= 6 && pageNumTrailingLines / lines.length >= 0.7) {
        return true;
    }

    return false;
}

/**
 * Split text cleanly along line/paragraph boundaries while preserving table rows together.
 */
function splitByStructuralBlocks(text, maxChars) {
    if (text.length <= maxChars) {
        return [text];
    }

    // Prefer blank-line paragraphs first; fall back to single newlines if a page has dense lines
    const rawBlocks = text.includes('\n\n') ? text.split(/\n\n+/) : text.split('\n');
    const blocks = [];

    for (const block of rawBlocks) {
        const trimmed = block.trim();
        if (!trimmed) {
            continue;
        }

        if (trimmed.length <= maxChars) {
            blocks.push(trimmed);
        } else {
            // Split oversized line-dense blocks by single newline, then sentence boundaries
            const subLines = trimmed.split('\n');
            for (const subLine of subLines) {
                if (subLine.length <= maxChars) {
                    blocks.push(subLine);
                } else {
                    const sentences = subLine.split(/(?<=[.!?])\s+/);
                    blocks.push(...sentences);
                }
            }
        }
    }

    const chunks = [];
    let current = '';

    for (const block of blocks) {
        const separator = current ? '\n\n' : '';
        if (current && current.length + separator.length + block.length > maxChars) {
            chunks.push(current.trim());
            current = block;
        } else {
            current += separator + block;
        }
    }

    if (current.trim()) {
        chunks.push(current.trim());
    }

    return chunks;
}

/**
 * Extract structural sections from a single 10-K page by splitting on heading lines.
 */
function splitPageIntoSections(cleanText, activeHeading) {
    const lines = cleanText.split('\n');
    const sections = [];
    let currentHeading = activeHeading;
    let buffer = [];

    for (const line of lines) {
        const trimmed = line.trim();
        // Skip standalone trailing page numbers or "Table of Contents" markers
        if (/^table of contents$/i.test(trimmed) || /^\d{1,3}$/.test(trimmed)) {
            continue;
        }

        if (isHeadingLine(trimmed)) {
            const body = buffer.join('\n').trim();
            if (body) {
                sections.push({ heading: currentHeading, body });
                buffer = [];
            }
            currentHeading = trimmed;
        } else {
            buffer.push(line);
        }
    }

    const remaining = buffer.join('\n').trim();
    if (remaining) {
        sections.push({ heading: currentHeading, body: remaining });
    }

    return { sections, lastHeading: currentHeading };
}

/**
 * Build an informative contextual prefix prepended to every structural chunk.
 */
function buildChunkRecord(docMeta, pageNumber, chunkIndex, heading, section, bodyText) {
    const safePrefix = docMeta.sourceFile.replace(/[^a-zA-Z0-9]+/g, '_').replace(/^_|_$/g, '');
    const id = `${safePrefix}__p${String(pageNumber).padStart(3, '0')}__c${String(chunkIndex).padStart(2, '0')}`;
    const hasTable = detectHasTable(bodyText);

    const headerLabel = `[Doc: ${docMeta.docTitle} | Period: ${docMeta.period} | Page: ${pageNumber} | Section: ${section}${heading ? ` | Heading: ${heading}` : ''}]`;
    const text = `${headerLabel}\n${bodyText.trim()}`;

    const metadata = {
        sourceFile: docMeta.sourceFile,
        docTitle: docMeta.docTitle,
        docType: docMeta.docType,
        fiscalYear: docMeta.fiscalYear,
        quarter: docMeta.quarter,
        period: docMeta.period,
        pageNumber,
        section,
        heading: heading || section,
        hasTable,
        text,
    };

    const contentHash = crypto
        .createHash('sha256')
        .update(JSON.stringify(metadata))
        .digest('hex')
        .slice(0, 16);

    return { id, contentHash, text, metadata };
}

/**
 * Structurally chunk all pages of a PDF document into metadata-rich records.
 */
function chunkDocument(fileName, pages) {
    const docMeta = parseDocumentMetadata(fileName, pages);
    const records = [];

    let currentSection = 'general';
    let currentHeading = docMeta.docTitle;
    let currentItemSection = null;

    for (let i = 0; i < pages.length; i++) {
        const page = pages[i];
        const pageNumber = page.metadata?.loc?.pageNumber || i + 1;
        const cleanText = normalizePdfText(page.pageContent || '');

        if (!cleanText || isLowValuePage(cleanText, pageNumber)) {
            continue;
        }

        if (docMeta.docType === 'quarterly-update') {
            const firstLine = cleanText.split('\n').map((l) => l.trim()).find(Boolean) || '';
            const slideHeading = isHeadingLine(firstLine) ? firstLine : firstLine.slice(0, 80);
            const slideSection = classifySection(slideHeading, cleanText, 'general');

            const parts =
                cleanText.length <= MAX_SLIDE_CHUNK_CHARS
                    ? [cleanText]
                    : splitByStructuralBlocks(cleanText, MAX_SLIDE_SPLIT_CHARS);

            parts.forEach((part, idx) => {
                if (part.length < MIN_CHUNK_CHARS && parts.length > 1) {
                    return;
                }
                records.push(
                    buildChunkRecord(docMeta, pageNumber, idx + 1, slideHeading, slideSection, part)
                );
            });
        } else {
            // 10-K / 10-Q / long-form report: split structurally by heading and paragraphs
            const { sections, lastHeading } = splitPageIntoSections(cleanText, currentHeading);
            currentHeading = lastHeading;

            let pageChunkIdx = 1;
            for (const sec of sections) {
                const itemSec = mapItemToSection(sec.heading);
                if (itemSec) {
                    currentItemSection = itemSec;
                    currentSection = itemSec;
                }

                // Inside Item 1A Risk Factors or Item 8 Financial Statements, keep section consistent
                const lockedSection =
                    currentItemSection === 'risk_factors' || currentItemSection === 'financial_statements'
                        ? currentItemSection
                        : null;

                currentSection = classifySection(
                    sec.heading,
                    sec.body,
                    currentItemSection || currentSection,
                    lockedSection
                );
                const subChunks = splitByStructuralBlocks(sec.body, MAX_10K_CHUNK_CHARS);

                for (const subChunk of subChunks) {
                    if (subChunk.length < MIN_CHUNK_CHARS && subChunks.length > 1) {
                        continue;
                    }
                    records.push(
                        buildChunkRecord(docMeta, pageNumber, pageChunkIdx++, sec.heading, currentSection, subChunk)
                    );
                }
            }
        }
    }

    return { docMeta, records };
}

export {
    formatPeriodTag,
    normalizePdfText,
    parseDocumentMetadata,
    chunkDocument,
};
