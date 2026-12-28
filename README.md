# Dialectometry Distances
This repo contains the code for the preprocessing, experiment and evaluation of models for the dialectometry distances project.

## Data Preprocessing
- `treebank_analysis.ipynb` checks the size of the sentences in the `ud-treebanks-v2.19` so that we can make an informed decision about the sentence lengths we want to keep for our training, validation and test sets.

- `dataset_split.py` takes as input the `ud-treebanks-v2.19` and resamples it. The treebanks that are selected are those that contain
at least 320 sentences of 9 to 30 words (excluding PUNCT). The split performed holds 200 sentences as the train set, 20 sentences as the dev set and 100 sentences
as the test set. From originally 402 treebanks, 228 treebanks meet this requirement (in fact it is 229 but we also drop UD_Tangut-MiCA because the romanization fails). 
The newly sampled datasets are saved at `ud-treebanks-v2.19-samples`.

- `romanize_files.py` takes as input `ud-treebanks-v2.19-samples` and romanizes the text. The files are stored in
`ud-treebanks-v2.19-samples-romanized`.

- `check_romanization.py` compares `ud-treebanks-v2.19-samples-romanized` against `ud-treebanks-v2.19-samples` across all split files (687 files for the initial 229 treebanks) to catch silent `uroman` failures: 
unconverted non-Latin letters in `FORM`, `LEMMA`, or `# text =`; 
collapsed/empty/`_` tokens (separating source-masked corpora); 
newly introduced `?` or `U+FFFD` characters; unexpected internal spaces; 
and missing/misaligned splits. 
It also reports whether `Translit=` or `LTranslit=` is available in `MISC`. 
  - **Dropped (complete romanization failure):** `UD_Tangut-MiCA` (6,323/6,323 non-`PUNCT` tokens left in Tangut script).
  - **Source-masked treebanks (all `_` in raw UD, not a `uroman` bug):** `UD_Arabic-NYUAD`, `UD_English-ESL`, `UD_English-GUMReddit`, `UD_Japanese-BCCWJ`, and `UD_Japanese-BCCWJLUW` 
  
- `postprocess.py` takes as input the `ud-treebanks-v2.19-samples-romanized` and creates a new folder, `ud-treebanks-v2.19-samples-romanized-clean` that replaces empty tokens in the form and lemma column of the conllu with _

- `romanize_arabic.py` is an alternative way to romanize the Arabic language using the Translit from the Misc column instead of uroman.

- `pud_split.py` takes the `pud-treebanks` from `ud-treebanks-v2.19` and splits them into train (800), dev (100), test (100) sentences. The result is stored in a folder called `pud-split`.
To extract the pud treebanks from the `ud-treebanks-v2.19` we used the following commands:
```
mkdir pud-treebanks
find ud-treebanks-v2.19 -type d -name "*PUD" -exec cp -r {} pud-treebanks/ \;
```
and then we manually added the `UD_Japanese-PUDLUW`

## Model Training
- `stanza_bert.ipynb` is used to train Stanza models using multilingual word embeddings.
- `stanza_fastttext.ipynb` is used to train Stanza models using FastText embeddings.
- `stanza_no_embeds.ipynb` is used to train Stanza models without any embeddings.
All these experiments create a `parsed_data` folder containing the output of a model on a particular language and `test_data` which contains the gold test data.

Example:
```
parsed_data
├── af_afribooms-on-af_afribooms-ud-test.conllu
├── af_afribooms-on-de_gsd-ud-test.conllu
├── af_afribooms-on-el_gud-ud-test.conllu
├── af_afribooms-on-it_isdt-ud-test.conllu
├── de_gsd-on-af_afribooms-ud-test.conllu
├── de_gsd-on-de_gsd-ud-test.conllu
├── de_gsd-on-el_gud-ud-test.conllu
├── de_gsd-on-it_isdt-ud-test.conllu
├── el_gud-on-af_afribooms-ud-test.conllu
├── el_gud-on-de_gsd-ud-test.conllu
├── el_gud-on-el_gud-ud-test.conllu
├── el_gud-on-it_isdt-ud-test.conllu
├── it_isdt-on-af_afribooms-ud-test.conllu
├── it_isdt-on-de_gsd-ud-test.conllu
├── it_isdt-on-el_gud-ud-test.conllu
└── it_isdt-on-it_isdt-ud-test.conllu
```
```
test_data
├── af_afribooms-ud-test.conllu
├── de_gsd-ud-test.conllu
├── el_gud-ud-test.conllu
└── it_isdt-ud-test.conllu
```
## Evaluation
- `evaluation.ipynb` performs the evaluation using ud-tools eval and stores the results in the folder `metrics`.
- `matrix.ipynb` creates a matrix that holds the metrics we have evaluated.
