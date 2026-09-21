const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell,
  WidthType, ShadingType, AlignmentType, BorderStyle, ImageRun, PageBreak,
} = require("docx");

const ROOT = path.resolve(__dirname, "..");
const FIG = path.join(ROOT, "results", "figures");
const OUT = path.join(ROOT, "docs", "MigrantVoice_Phase1_Report.docx");

const PAGE_WIDTH_DXA = 12240; // US Letter
const MARGIN_DXA = 1080;
const CONTENT_WIDTH_DXA = PAGE_WIDTH_DXA - 2 * MARGIN_DXA;

function h1(text) {
  return new Paragraph({ text, heading: HeadingLevel.HEADING_1, spacing: { before: 300, after: 150 } });
}
function h2(text) {
  return new Paragraph({ text, heading: HeadingLevel.HEADING_2, spacing: { before: 240, after: 120 } });
}
function p(text, opts = {}) {
  return new Paragraph({
    children: [new TextRun({ text, ...opts })],
    spacing: { after: 160 },
    alignment: AlignmentType.JUSTIFIED,
  });
}
function pRuns(runs, opts = {}) {
  return new Paragraph({ children: runs, spacing: { after: 160 }, alignment: AlignmentType.JUSTIFIED, ...opts });
}
function bullet(text) {
  return new Paragraph({ text, bullet: { level: 0 }, spacing: { after: 80 } });
}
function boldRun(t) { return new TextRun({ text: t, bold: true }); }
function italicRun(t) { return new TextRun({ text: t, italics: true }); }

function cell(text, opts = {}) {
  const { width, bold = false, shade = null, align = AlignmentType.LEFT } = opts;
  return new TableCell({
    width: { size: width, type: WidthType.DXA },
    shading: shade ? { type: ShadingType.CLEAR, fill: shade } : undefined,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({
      alignment: align,
      children: [new TextRun({ text: String(text), bold })],
    })],
  });
}

function makeTable(headers, rows, colWidths) {
  const total = colWidths.reduce((a, b) => a + b, 0);
  const scale = CONTENT_WIDTH_DXA / total;
  const widths = colWidths.map((w) => Math.round(w * scale));
  const headerRow = new TableRow({
    children: headers.map((htext, i) => cell(htext, { width: widths[i], bold: true, shade: "D9E2F3", align: AlignmentType.CENTER })),
    tableHeader: true,
  });
  const bodyRows = rows.map((r) => new TableRow({
    children: r.map((v, i) => cell(v, { width: widths[i], align: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER })),
  }));
  return new Table({
    width: { size: CONTENT_WIDTH_DXA, type: WidthType.DXA },
    columnWidths: widths,
    rows: [headerRow, ...bodyRows],
  });
}

function figure(filename, caption, widthPx = 500) {
  const filePath = path.join(FIG, filename);
  const data = fs.readFileSync(filePath);
  const w = widthPx, h = Math.round(widthPx * 0.72);
  return [
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { before: 120, after: 40 },
      children: [new ImageRun({ type: "png", data, transformation: { width: w, height: h } })],
    }),
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { after: 200 },
      children: [new TextRun({ text: caption, italics: true, size: 18 })],
    }),
  ];
}

const doc = new Document({
  styles: {
    default: {
      document: { run: { font: "Calibri", size: 22 } }, // 11pt
    },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", run: { bold: true, size: 30, color: "1F3864" }, paragraph: { spacing: { before: 300, after: 150 } } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", run: { bold: true, size: 25, color: "2E5395" }, paragraph: { spacing: { before: 240, after: 120 } } },
    ],
  },
  sections: [{
    properties: {
      page: { size: { width: PAGE_WIDTH_DXA, height: 15840 }, margin: { top: MARGIN_DXA, bottom: MARGIN_DXA, left: MARGIN_DXA, right: MARGIN_DXA } },
    },
    children: [
      // ---- Title block ----
      new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 }, children: [new TextRun({ text: "MigrantVoice: Multilingual Worker Assistant", bold: true, size: 34, color: "1F3864" })] }),
      new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 260 }, children: [new TextRun({ text: "Phase I Report — Internal Evaluation II", bold: true, size: 26, color: "444444" })] }),
      new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 40 }, children: [boldRun("Name: "), new TextRun("Akshara.K")] }),
      new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 300 }, children: [boldRun("Registration Number: "), new TextRun("2403717673722003")] }),

      h1("1. Abstract"),
      p("MigrantVoice: Multilingual Worker Assistant is an AI-powered Natural Language Processing (NLP) system designed to address the communication, language, and information-access challenges faced by migrant workers. Migrant workers often move across regions where they may not be familiar with the local language, making it difficult to communicate workplace issues, access healthcare, understand government services, report grievances, or obtain reliable information. MigrantVoice provides a simple voice- and text-based multilingual interface through which workers can communicate in their preferred language."),
      p("The system integrates six major NLP concepts: Speech Processing, Multilingual NLP, Machine Translation, Named Entity Recognition (NER), Text Classification, and Question Answering (QA). Speech Processing converts spoken queries into text, while multilingual language processing identifies and handles different Indian languages. Machine Translation enables conversion between regional languages and a common processing language, allowing the system to understand and respond to users across languages. NER extracts important information such as names, locations, organizations, dates, employment details, and service-related entities from user queries. Text Classification categorizes complaints and requests into domains such as wages, employment, healthcare, housing, legal assistance, government schemes, transportation, and workplace safety. The Question Answering module then retrieves relevant information from a curated knowledge base and provides a simple, understandable response in the user's preferred language."),
      p("By combining these NLP capabilities into a unified platform, MigrantVoice aims to create an inclusive, accessible, and intelligent communication bridge between migrant workers and essential public, employment, healthcare, and support services. The proposed system demonstrates how multilingual NLP can be applied to a meaningful real-world social problem while providing a scalable framework for supporting diverse migrant communities."),

      h1("2. Scope of Phase I"),
      p("Phase I implements and evaluates the first three of the six planned NLP concepts across 7 languages (English, Hindi, Bengali, Odia, Marathi, Tamil, Telugu) and 8 service domains (wages, employment, healthcare, housing, legal aid, government schemes, transport, workplace safety):"),
      bullet("Concept 1 — Multilingual NLP / Language Identification: detect which language (or romanised variant) an incoming message is written in."),
      bullet("Concept 2 — Machine Translation: translate a worker's message into English (the pivot language) and system responses back into the worker's language."),
      bullet("Concept 3 — Text Classification: route a message into one of the 8 service domains."),
      p("Named Entity Recognition, Question Answering, and Speech Processing are scoped for Phase II; entity-span annotations are already captured in the Phase I corpus so Phase II can reuse it directly."),
      pRuns([boldRun("Out of scope / explicit limitations: "), new TextRun("the 8-domain × 7-language grievance-classification label space has no existing public benchmark, so a synthetic corpus was authored (Section 3) — this is a documented design choice, not a substitute for real data. Romanised text is used only for Language Identification, since the translation model expects native-script input. NLLB-200 is used pretrained/unmodified, with no fine-tuning.")]),

      h1("3. Data Collection and Pre-processing"),
      h2("3.1 Why a synthetic corpus"),
      p("No public dataset labels worker-grievance text with this project's exact 8-domain taxonomy across all 7 target languages. Rather than force-fit a mismatched dataset, a parallel, slot-templated synthetic corpus was authored:"),
      bullet("32 hand-written sentence templates (4 per domain × 8 domains), each authored in parallel across all 7 languages with identical slot placeholders (e.g. {AMOUNT}, {EMPLOYER}, {DURATION})."),
      bullet("An index-aligned multilingual slot lexicon: 8 slot types (amounts, durations, places, employers, documents, welfare schemes, trades, dates), each with 6 realisations per language, aligned by index so filling the same slot index into every language's template produces a genuine parallel sentence."),
      bullet("Noise simulation: ~30% of sentences receive simulated noise — English text gets common ASR (speech-recogniser) word confusions (e.g. \"wages\" → \"wedges\"); native-script text gets low-literacy phone-typing noise (dropped vowel signs, duplicated characters, missing terminal punctuation)."),
      bullet("Romanisation / code-mixing: Hindi, Bengali and Tamil sentences are additionally transliterated into Latin script with common English loanwords spliced in, producing 3 extra Language-ID classes (hi-rom, bn-rom, ta-rom) that mimic real \"Hinglish\"-style helpline text."),
      bullet("Entity spans: filling each template slot records its exact character offset and entity type (MONEY, DURATION, LOCATION, ORG, DOCUMENT, SCHEME, OCCUPATION, DATE) — reserved for Phase II Named Entity Recognition."),
      p("Result: 1,905 unique utterances after exact-duplicate removal, across 10 language variants (7 native scripts + 3 romanised) and 8 domains, reasonably balanced (226–247 utterances per domain)."),
      ...figure("domain_distribution.png", "Figure 1. Utterance count by domain and split.", 480),
      ...figure("lang_distribution.png", "Figure 2. Utterance count by language and split.", 480),

      h2("3.2 Real external data"),
      p("To avoid relying solely on self-generated text, a real, mined parallel corpus sample was pulled from AI4Bharat Samanantar — 200 genuine English↔Indic sentence pairs per language (Hindi, Bengali, Odia, Marathi, Tamil, Telugu; 1,200 pairs total), streamed directly via HTTP range requests against the dataset's public Parquet shards (no full-file download, no login required). This provides an external validity check for the Machine Translation evaluation, independent of the authored templates. Meta's FLORES-200 and AI4Bharat's IN22 benchmarks were also investigated but returned HTTP 401 — gated behind a Hugging Face account login that this non-interactive environment could not complete; Samanantar was confirmed openly accessible and was used instead."),

      h2("3.3 Cleaning and splitting"),
      bullet("Unicode normalisation: NFC normalisation and stripping of zero-width/control characters (ZWJ/ZWNJ/BOM), which commonly corrupt copy-pasted Indic text."),
      bullet("Deduplication: 14 exact duplicate (text, language, domain) rows removed."),
      bullet("Leakage-safe splitting: splitting is done at the (template, slot-combination) level, not the row level — every language's realisation of a given template+slot-combination is forced into the same split (70% train / 15% dev / 15% test). This prevents near-identical sentences differing only by language from leaking across train/test, and keeps every parallel MT sentence pair fully inside one split. Final split sizes: 1,267 train / 323 dev / 315 test rows."),

      new Paragraph({ children: [new PageBreak()] }),

      h1("4. Concept 1 — Multilingual NLP: Language Identification"),
      h2("4.1 Technique"),
      p("Two systems were implemented and compared:"),
      bullet("Rule-based baseline: majority-vote Unicode-script detection (Devanagari / Bengali / Oriya / Tamil / Telugu / Latin block ranges). Zero training required, but structurally cannot separate languages sharing a script (Hindi vs Marathi, both Devanagari) or tell romanised Indic text from genuine English (both pure Latin)."),
      bullet("ML classifier: character 1–3 gram TF-IDF features + linear SVM (one-vs-rest), trained on the 1,267-row train split. Character n-grams were chosen over word n-grams because Tamil/Telugu do not tokenise reliably on whitespace."),

      h2("4.2 Evaluation (reliability & accuracy)"),
      makeTable(
        ["Split", "System", "Accuracy", "Macro-P", "Macro-R", "Macro-F1"],
        [
          ["dev", "rule-based", "0.752", "0.499", "0.600", "0.532"],
          ["dev", "ML (char-ngram SVM)", "1.000", "1.000", "1.000", "1.000"],
          ["test", "rule-based", "0.768", "0.503", "0.600", "0.536"],
          ["test", "ML (char-ngram SVM)", "1.000", "1.000", "1.000", "1.000"],
        ],
        [1600, 3600, 1600, 1600, 1600, 1600],
      ),
      p("Where the rule-based system breaks down (test split): its accuracy on romanised rows is 0% (it always guesses \"en\" for Latin script), versus 86.4% on native-script rows and 89.3% on noisy rows. The ML classifier is robust to all three (100% on noisy, 100% on romanised, 100% on native). This is the central reliability finding for Concept 1: script-only detection is fundamentally blind to romanisation, which is common in real low-literacy/bilingual helpline text; a supervised model resolves it."),
      p("Generalisation probe: on 14 brand-new, hand-written sentences never seen during data generation (2 per language, different phrasing/vocabulary from any template), the ML LID scored 100% and the rule-based baseline 85.7% — confirming the ML model's ceiling performance is not solely a template-memorisation artefact for this task (script/orthography-level cues generalise well), in contrast with Concept 3 below."),
      pRuns([boldRun("Honest caveat: "), new TextRun("100% in-distribution accuracy is expected given the templated corpus's bounded slot vocabulary — it should be read as an upper bound, tested further via the generalisation probe and noisy/romanised subset breakdown above.")]),
      ...figure("lid_confusion_ml_test.png", "Figure 3. LID confusion matrix — ML classifier, test split.", 420),
      ...figure("lid_confusion_rule_test.png", "Figure 4. LID confusion matrix — rule-based baseline, test split.", 420),

      new Paragraph({ children: [new PageBreak()] }),

      h1("5. Concept 2 — Machine Translation"),
      h2("5.1 Technique"),
      p("Training a competitive NMT system from scratch for 7 languages is infeasible at this data scale. NLLB-200-distilled-600M (Meta AI) is used pretrained/unmodified as the pivot translator, run fully offline/locally (no third-party API, so grievance text — which can include employer names and personal detail — never leaves the device). Implementation effort focuses on (a) correct NLLB-200 language routing for all 7 languages, (b) batching + beam search (beam=4) for inference, and (c) a two-reference-set BLEU/chrF evaluation harness."),

      h2("5.2 Evaluation (reliability & accuracy)"),
      p("Evaluated on two independent reference sets, in both pipeline directions: (1) Synthetic — the authored parallel_pairs, dev+test, 384 sentence pairs; (2) Samanantar real-world sample — 30 sentences/language, mined open-domain text."),
      pRuns([boldRun("Synthetic reference set (n=64 sentence pairs per language, dev+test):")]),
      makeTable(
        ["Language", "xx→en BLEU", "xx→en chrF", "en→xx BLEU", "en→xx chrF"],
        [
          ["Hindi", "60.8", "76.5", "40.5", "67.8"],
          ["Bengali", "47.0", "68.6", "30.8", "63.3"],
          ["Odia", "51.7", "71.3", "18.2", "59.6"],
          ["Marathi", "53.4", "71.8", "29.5", "62.7"],
          ["Tamil", "52.0", "71.6", "24.2", "66.0"],
          ["Telugu", "51.4", "70.9", "23.9", "65.0"],
        ],
        [2200, 1900, 1900, 1900, 1900],
      ),
      pRuns([boldRun("Samanantar real-world reference set (n=30 sentence pairs per language, xx→en direction only):")]),
      makeTable(
        ["Language", "BLEU", "chrF"],
        [
          ["Hindi", "33.2", "56.0"],
          ["Bengali", "22.4", "44.0"],
          ["Odia", "26.1", "51.9"],
          ["Marathi", "20.0", "45.5"],
          ["Tamil", "17.0", "41.2"],
          ["Telugu", "14.4", "44.3"],
        ],
        [2200, 1900, 1900],
      ),
      p("Pooled: xx→en BLEU 37.5 / chrF 59.5; en→xx BLEU 27.8 / chrF 64.0 (both reference sets combined, all 6 languages)."),
      pRuns([boldRun("Reliability findings:")]),
      bullet("Direction asymmetry: translating into English is consistently easier than translating out of English (e.g. Hindi: 60.8 vs 40.5 BLEU; Odia: 51.7 vs 18.2 BLEU) — expected, since generating fluent, morphologically rich Indic output is harder for any NMT system than generating English."),
      bullet("Synthetic vs real-world gap: every language scores markedly lower on the real Samanantar sample than on the synthetic templates (e.g. Hindi 60.8 → 33.2 BLEU, Telugu 51.4 → 14.4 BLEU) — the external-validity check working as intended: in-domain synthetic scores substantially over-state open-domain translation quality."),
      bullet("Language ranking (real-world, xx→en): Hindi (33.2) is clearly the strongest; Odia and Marathi mid-range (26.1, 20.0); Tamil and Telugu weakest (17.0, 14.4) — broadly consistent with NLLB-200's published per-language resourcing."),

      h1("6. Concept 3 — Text Classification"),
      h2("6.1 Technique"),
      p("Two classifiers were trained to directly test whether translation is necessary before domain routing:"),
      bullet("English-pivot classifier: word 1–2 gram TF-IDF + linear SVM, trained only on English rows (149 rows) — the translate-then-classify deployment route."),
      bullet("Multilingual-native classifier: character 1–3 gram TF-IDF + linear SVM, trained on all language variants directly (1,267 rows, 10 language variants), no translation step."),

      h2("6.2 Evaluation"),
      makeTable(
        ["Model", "Split", "Accuracy", "Macro-F1"],
        [
          ["English-pivot", "dev", "1.000", "1.000"],
          ["English-pivot", "test", "1.000", "1.000"],
          ["Multilingual-native", "dev", "0.981", "0.981"],
          ["Multilingual-native", "test", "0.981", "0.981"],
        ],
        [3200, 1600, 1600, 1600],
      ),
      p("Per-language breakdown (multilingual-native, test split): every native script scores 100% (bn, hi, mr, or, ta, te, en); the romanised classes are markedly weaker — bn-rom 90.9%, hi-rom 72.7%, ta-rom 84.6% (small n=11–13 each). This shows the multilingual classifier's weak point precisely: transliterated/code-mixed text is harder to route than clean native-script or clean English text, even though it is easy for the same model's Language-ID task (Section 4)."),
      pRuns([boldRun("Generalisation probe: "), new TextRun("on the 14 out-of-template sentences, domain accuracy dropped to 64.3% (vs 98%+ in-distribution) — unlike Language ID, domain classification leans more heavily on template-specific lexical cues, and is more exposed to memorisation on this small synthetic corpus. A production system would need a substantially larger and more lexically diverse training set before the near-ceiling in-distribution numbers could be trusted at face value.")]),
      ...figure("classification_confusion_ml_test.png", "Figure 5. Domain classification confusion matrix — multilingual-native classifier, test split.", 460),

      new Paragraph({ children: [new PageBreak()] }),

      h1("7. Integration Evaluation (Concepts 1 + 2 + 3 end-to-end)"),
      p("The full LID → MT → Classification pipeline is run end-to-end and compared against the no-translation route (multilingual-native classifier directly), with an oracle-LID ablation to isolate error sources."),
      h2("7.1 In-distribution test-split sample (n=175, 25/language)"),
      makeTable(
        ["Metric", "Value"],
        [
          ["LID accuracy on sample", "1.000"],
          ["End-to-end accuracy, translate route (predicted LID)", "1.000"],
          ["End-to-end accuracy, translate route (oracle LID)", "1.000"],
          ["Accuracy, native route (no MT)", "1.000"],
        ],
        [5600, 2000],
      ),
      p("Every route hits the same ceiling as the standalone evaluations in Sections 4 and 6, for the same reason: this sample is drawn from the same bounded, templated in-distribution corpus. It confirms there is no extra error introduced purely by chaining the three modules together on easy input, but — exactly as flagged above — it is not a discriminating result on its own."),

      h2("7.2 Out-of-template probe (n=14, hand-written, harder)"),
      p("The same translate-route vs native-route comparison, re-run on the 14 brand-new probe sentences, gives a genuinely discriminating result:"),
      makeTable(
        ["Route", "Accuracy"],
        [
          ["Translate route (LID → MT → English-pivot classifier)", "28.6%"],
          ["Native route (multilingual-native classifier, no MT)", "64.3%"],
        ],
        [5600, 2000],
      ),
      p("The native route is more than 2× more accurate on novel phrasing. Inspecting the translations shows this is not an MT quality problem — e.g. the Hindi wages complaint translates fluently to \"The factory owner has refused to pay my full salary this month\", yet the English-pivot classifier still misroutes it to healthcare. The bottleneck is the downstream classifier's training data size: the English-pivot classifier saw only 149 English training rows, versus 1,267 rows across all languages for the multilingual-native classifier."),
      pRuns([boldRun("Core integration finding: "), new TextRun("for this task, at this data scale, skipping translation and classifying natively is more robust than translating first, because the translation step is not where the errors come from — the narrower English-only training set for the post-translation classifier is. A production system would need either (a) a much larger English training set for the pivot classifier, or (b) to default to the native-route classifier and use MT only for entity/QA modules that genuinely require it (Phase II).")]),

      h1("8. Summary of Design Decisions"),
      makeTable(
        ["Decision", "Rationale"],
        [
          ["Synthetic parallel corpus with noise + romanisation", "No public dataset fits this domain × language label space; simulated noise/romanisation tests robustness beyond clean text"],
          ["Real Samanantar sample as second MT reference", "External validity check independent of authored templates"],
          ["Split at (template, slot-combo) level", "Prevents near-duplicate leakage across train/dev/test"],
          ["Char n-gram features for LID and native classifier", "Script-agnostic; robust to Tamil/Telugu's unreliable whitespace tokenisation"],
          ["Pretrained NLLB-200 (no fine-tuning)", "Training NMT from scratch is infeasible at this scale; local/offline inference protects sensitive worker data"],
          ["Standalone + integrated evaluation, with oracle-LID ablation", "Directly attributes end-to-end error to its source stage (LID vs MT vs classifier)"],
        ],
        [3200, 4400],
      ),

      h1("9. Limitations and Phase II Outlook"),
      bullet("In-distribution near-ceiling accuracy on the synthetic corpus should be read as an upper bound; the generalisation probe shows this is reasonably safe for Language ID but a real risk for domain classification, motivating a larger/more diverse corpus before production use."),
      bullet("The MT pipeline is scoped to canonical scripts; romanised input would need a transliteration-back-to-native step before translation, left for future work."),
      bullet("Phase II will add Named Entity Recognition (reusing the entity spans already captured in this corpus), a Question-Answering module over a worker-rights knowledge base, and Speech Processing (real ASR/TTS, beyond the text-noise simulation used here)."),
    ],
  }],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(OUT, buf);
  console.log("Wrote", OUT, buf.length, "bytes");
});
