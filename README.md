<h1>Separating inflammatory from malignant oral ulceration through meta-learned contrastive image-text alignment</h1>

An oral ulcer can look unremarkable in a photograph even when its history raises concern. This project studies how much each source of evidence contributes to distinguishing malignant from inflammatory lesions, especially when the two disagree.

| What the photograph captures | What the history adds |
| :--- | :--- |
| The ulcer margin, base and surrounding mucosa at the index visit | Age, sex, oral subsite, duration, recent change, pain, induration, tobacco or betel exposure, and previous similar ulceration |

## From a lesion pair to a hospital comparison

Each photograph and its corresponding history share a lesion identifier. A symmetric contrastive loss rewards the model for matching the photograph to the correct history and the history to the correct photograph. The binary analysis keeps dysplasia separate and records missing answers without filling them in.

During training, one hospital supplies a balanced set of confirmed cases for a small adjustment shared by both encoders. A different hospital supplies the cases used to measure the effect of that adjustment. The transfer analysis varies the number of local examples from zero to twenty per class.

### Study populations

| Population | Lesions or encounters | Study design |
| --- | ---: | --- |
| Development | 2,776 | Fitting and calibration at hospitals A–D |
| Internal test | 694 | A held-out fifth from the same hospitals |
| Held-out hospitals | 748 | Transfer to hospitals E and F |
| External validation | 918 | Two independent hospitals in a fourth region |
| Silent window | 1,102 | Scored encounters before clinicians could see the score |
| Open-label window | 618 | Encounters after the score became visible |

These counts describe the study cohorts. The analysis reports eligible cases separately for each comparison.

## Working with the study records

The study data require a data-use agreement. Keep the coded records outside the project and retain the assigned patient, hospital and cohort partitions. [Input formats](tables.txt) describes the four components of the embedding directory and the alternative photograph registry.

**Image embeddings** enter through a trainable projection. The supplied vectors remain fixed while the history encoder, projection and shared adjustment learn from paired records.

**Original photographs** support image pretraining and analyses of motion blur, lighting, rotation and compression. Use the photograph registry in place of the embedding directory for these analyses.

<details>
<summary>Install, inspect the cohort and fit the paired model</summary>

Use Python 3.12. Run the commands from the project root with the authorized embedding directory named <code>study-data</code> beside the project.

```sh
python -m pip install -r code/requirements.txt
python code/ulcer.py audit ../study-data counts.json
```

Review the cohort totals, hospital assignments and eligible cases in `counts.json` before fitting. [Study settings](code/design.yaml) separates the published values from engineering defaults.

```sh
python code/ulcer.py fit ../study-data paired.pt
python code/ulcer.py evaluate ../study-data held.json --state paired.pt --cohort held
python code/ulcer.py shots ../study-data adaptation.json --state paired.pt --cohort held
```

Use the same input files and settings throughout. Replace `held` with `internal`, `external`, `silent` or `visible` to select another cohort.

</details>

## Reading the analyses

The cohort reports pair discrimination with calibration. They include ROC area with DeLong intervals, calibration slope and intercept, predictive values, and net benefit across decision thresholds. Hospital-level reports separate prediction-set coverage from the proportion of encounters with usable inputs.

The reader analysis compares unaided, score-only and assisted readings of the same lesions. The window analysis describes changes in time to decision, biopsy yield and alert burden. The before-and-after comparison is observational.

The project supports offline research and aggregate reporting. It provides no individual clinical recommendations.
