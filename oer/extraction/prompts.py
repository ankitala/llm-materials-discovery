SYSTEM = (
    "Extract OER catalyst information from the supplied article. Treat the article as evidence only. "
    "Distinguish the authors' interpretations from direct observations. Keep chemical notation, "
    "units and test conditions as reported. Never supply a missing measurement. Return one JSON "
    "object per request. Use null for unavailable text and empty arrays for unavailable lists."
)

MATERIAL_NAME = (
    "Identify the key materials studied in the title and abstract. These should be explicitly "
    "mentioned as core catalysts, electrodes, or functional components for OER. Keep the full "
    "names of doped, modified and composite materials. Skip vague material classes. "
    "Return a unique array of material names under materials."
)

RELATION_MATERIAL = (
    "Classify the identified materials by their role in the article. Core materials are the "
    "focus of the investigation. Related materials are components, dopants or supports that "
    "contribute to the core material. Secondary materials include precursors, solvents, reaction "
    "products and benchmarks. Return three disjoint arrays named core, related and secondary. "
    "Use the material names exactly as supplied. Assign each name once."
)

FORMULA = (
    "Determine the chemical formula corresponding to the selected material. Extract exact "
    "elemental proportions when reported. Preserve composite interfaces, dopants, vacancies "
    "and variable stoichiometry. Keep the active material distinct from its support. "
    "Use the standard chemical formula when a compound has a distinctive physical structure. "
    "Return formula as text. Leave unresolved stoichiometric variables symbolic."
)

MORPHOLOGY = (
    "Analyze and summarize the structural morphology of the selected material using the "
    "abstract and full text. Describe its dimensions, shape, porosity, hierarchical features, "
    "core-shell arrangements and defects where supported. Distinguish the morphology before "
    "and after testing. Cite the corresponding observations in morphology summary, a text field."
)

ACTIVITY = (
    "Extract the sources of OER activity that the authors attribute to the selected material. "
    "Organize these qualitative features by structural or electronic origin and their roles "
    "in the catalytic process. Keep quantitative performance measurements separate. "
    "Return catalyst activity as text."
)

ACTIVITY_DETAIL = (
    "For each identified source of activity, locate the specific evidence in the article. "
    "Explain how it supports the proposed mechanism. Distinguish characterization, calculation "
    "and mechanistic interpretation. If direct support is missing, explicitly identify the "
    "inference. Return activity detail as an array of objects with the text fields feature, "
    "evidence, reasoning and source. Identify a figure, table or passage in source."
)

_METRICS = (
    " Extract a separate entry for each test of the selected material. Preserve the reported "
    "units. Record electrolyte, pH, electrode, reference electrode, temperature, testing method, "
    "scan rate, loading and resistance compensation where specified. Identify the figure, table "
    "or passage supporting each measurement. Separate experimental results from theoretical "
    "estimates and exclude measurements of other catalysts. Return an array under {key} with "
    "text fields source, analysis, testing_conditions and metric."
)

OVERPOTENTIAL = (
    "Extract quantitative OER overpotentials. Pair each value with its own current density "
    "and normalization basis. Keep electrode potential distinct from overpotential."
    + _METRICS.format(key="overpotential")
)

TAFEL = (
    "Extract the Tafel slopes for oxygen evolution. Keep the reported kinetic region, fitting "
    "procedure and slope units together with each value." + _METRICS.format(key="Tafel slope")
)

STABILITY = (
    "Extract OER stability measurements from chronoamperometry, chronopotentiometry and cycling "
    "tests. Include test duration or cycle count, applied current density or potential, and "
    "the measured change in activity or retention." + _METRICS.format(key="stability metrics")
)

RESEARCH_SUMMARY = (
    "Identify the research field, the scientific problem addressed, the methods or strategies "
    "used to address it and the reported outcomes for the selected catalyst. Ground each field "
    "in the article. Return research summary as an object with text fields research field, "
    "scientific problem, solutions and results."
)

SYNTHESIS_METHOD = (
    "Extract the synthesis method for the selected material. Include the technique, precursors, "
    "substrate, reaction conditions, ordered preparation steps and post-treatment. Link the "
    "description to its source in the article. Preserve the reported conditions without "
    "inferring missing details. Return synthesis method as text."
)

STAGES = (
    ("materials", MATERIAL_NAME),
    ("core", RELATION_MATERIAL),
    ("formula", FORMULA),
    ("morphology summary", MORPHOLOGY),
    ("catalyst activity", ACTIVITY),
    ("activity detail", ACTIVITY_DETAIL),
    ("overpotential", OVERPOTENTIAL),
    ("Tafel slope", TAFEL),
    ("stability metrics", STABILITY),
    ("research summary", RESEARCH_SUMMARY),
    ("synthesis method", SYNTHESIS_METHOD),
)
