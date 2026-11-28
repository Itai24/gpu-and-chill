# Making the submission zip

Run from the repository folder, on the `submission` branch. Replace `ID1_ID2` with your IDs.
The zip is created one folder up.

```bash
ZIP="$(cd .. && pwd)/ID1_ID2.zip" && git archive --format=zip -o "$ZIP" HEAD Makefile include src && T=$(mktemp -d) && mkdir "$T/bin" && (cd "$T" && zip -q "$ZIP" bin/) && unzip -l "$ZIP"
```

To build here first, create the folder Git cannot store: `mkdir -p bin`, then `make`.
