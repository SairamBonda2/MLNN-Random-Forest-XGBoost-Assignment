# Final submission checklist

Complete these checks before uploading to the university submission portal:

- [ ] Upload the latest contents of this repository to the GitHub repository and verify the examiner can access it.
- [ ] In a clean Python environment, install `requirements.txt` and run `python src/primary_experiment_train.py`.
- [ ] Confirm the primary script completes and writes metrics, confusion matrices, ROC curves, EDA plots and feature-importance plots.
- [ ] Optionally run `python src/primary_experiment_train.py --keep-duplicates` to reproduce the duplicate-retention sensitivity analysis.
- [ ] Run the ChatGPT-attributed and Claude-attributed scripts separately and confirm both finish in the environment used for submission. Their protocols differ, so do not compare their raw metrics as if they were a controlled experiment.
- [ ] Check that the two prompt PDFs are complete and genuinely represent the prompts and outputs used. Do not edit or reconstruct prompt evidence after the fact.
- [ ] Confirm the report PDF is six pages, 12pt Arial body text, and includes your student name, student ID and working GitHub URL.
- [ ] Submit the report PDF or DOCX, both GenAI conversation PDFs, and the GitHub repository link as required by the brief.

## Important academic-integrity note

The revised report distinguishes code characteristics that can be observed from the two implementations from numerical model performance. Because the ChatGPT and Claude tracks use different preprocessing, splits/search objectives and tuning budgets, their reported scores are not a fair controlled comparison. The report therefore does not claim a numerical winner without a common rerun protocol. Make sure this accurately reflects the work you performed and follow your module's GenAI acknowledgement rules.
