# Music Segmentation Starter

Local first-pass pipeline for:

- exporting a sample MusicXML score
- converting MusicXML to MIDI
- extracting one real PDMX MIDI sample
- building a temporal note graph and orchestration-trend summaries

Quick start:

```powershell
python scripts/export_musicxml_sample.py
python scripts/convert_musicxml_to_midi.py --input data/samples/bwv66_6.musicxml --output data/converted/bwv66_6.mid
python scripts/extract_pdmx_midi_sample.py
python scripts/build_temporal_graph.py --input-midi data/converted/bwv66_6.mid --output-dir outputs/bwv66_6
```

To analyze a real PDMX sample instead:

```powershell
python scripts/build_temporal_graph.py --input-midi data/pdmx/sample_mid/QmUeCiRT39pBHBovAr7zC9z5URsTE3qZN7tjm9rSMKt8Mt.mid --output-dir outputs/pdmx_sample
```
