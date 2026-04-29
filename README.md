# Cross-Composer Motif and Music Segmentation Analysis

This repository is a workflow for comparing composers through:

- temporal note graphs
- structural segmentation
- motif clustering
- recurrence analysis
- cross-composer transfer experiments

## What the pipeline does

At a high level, the code:

1. reads symbolic scores in MusicXML or MIDI
2. converts them into note-level temporal graphs
3. builds windowed structural features
4. segments pieces into phrase-like units
5. learns segment embeddings for motif comparison
6. summarizes recurrence and cross-composer overlap

The outputs include:

- graph tables
- segmentation summaries
- motif cluster assignments
- embedding projections
- recurrence statistics
- cross-composer overlap tables

## Quick start

### Export a sample MusicXML score

```powershell
python scripts/export_musicxml_sample.py
```

### Convert MusicXML to MIDI

```powershell
python scripts/convert_musicxml_to_midi.py --input data/samples/bwv66_6.musicxml --output data/converted/bwv66_6.mid
```

### Extract one real PDMX MIDI sample

```powershell
python scripts/extract_pdmx_midi_sample.py
```

### Build a temporal graph for one score

```powershell
python scripts/build_temporal_graph.py --input-midi data/converted/bwv66_6.mid --output-dir outputs/bwv66_6
```

To analyze the extracted PDMX example instead:

```powershell
python scripts/build_temporal_graph.py --input-midi data/pdmx/sample_mid/QmUeCiRT39pBHBovAr7zC9z5URsTE3qZN7tjm9rSMKt8Mt.mid --output-dir outputs/pdmx_sample
```

## Cross-composer runs

The main orchestral comparison runner is:

```powershell
python scripts/run_full_methodology_pipeline.py --train-composer <composer> --transfer-composer <composer> --run-root <output_folder>
```

Available curated composer keys currently include:

- `beethoven`
- `brahms`
- `schoenberg`
- `wagner`

The script expects the corresponding local MIDI folders at the project root:

- `Beethoven_MIDI`
- `Brahms_MIDI`
- `Schoenberg_MIDI`
- `Wagner_MIDI`

### Example: Brahms trained on Schoenberg

```powershell
python scripts/run_full_methodology_pipeline.py --train-composer brahms --transfer-composer schoenberg --run-root outputs/paper_results_main
```

## Composer-only runs

If you already have a graph index from a larger run and want to train a single-composer model on just one corpus:

```powershell
python scripts/run_composer_only_pipeline.py --main-graph-index-csv outputs/paper_results_main/graphs/graph_dataset_index.csv --composer "Johannes Brahms" --period Romantic --run-root outputs/paper_results_brahms_only
```

Use this if you want:

- a composer-only motif space
- within-composer recurrence summaries

## Most important outputs

For a full cross-composer run, the outputs are usually:

- `data/selected_pieces.csv`
  - the exact curated corpus used in the run
- `motif_model/motif_clusters.csv`
  - segment-level cluster assignments
- `motif_model/embedding_projection.csv`
  - 2D projection of the learned segment space
- `motif_model/motif_retrieval_metrics.json`
  - transfer and validation retrieval accuracy
- `recurrence/composer_pair_overlap.csv`
  - the main composer-to-composer motif-distribution comparison
- `recurrence/composer_recurrence_summary.csv`
  - recurrence statistics grouped by composer
- `next_window_model/eval_metrics.json`
  - supporting structural forecasting metrics
