# Repository and reproducibility policy

## Clone, branch, and pin

The instructor publishes a tested commit SHA for each upstream repository. Students work from that snapshot:

```bash
git clone REPOSITORY_URL
cd REPOSITORY_NAME
git switch --detach COURSE_COMMIT_SHA
git switch -c course/week-N-student-name
```

Record `git rev-parse HEAD` before making changes. Do not silently update the repository or model weights during an assignment.

## Keep upstream code outside submissions

Do not commit an entire external repository into the course repository. Submit only:

- a patch from `git diff` or a small fork/branch;
- student-authored scripts and notebooks;
- experiment records and artifacts;
- a lockfile or environment export when dependencies change.

## Model and data pinning

Record model identifier, revision or checksum, data version, split, preprocessing, decoding options, and random seed. If weights download from a model hub or CDN, record the resolved filename or revision.

## License check

Code and model weights can have different licenses. Dataset licenses can impose additional conditions. Every capstone includes a table listing the license and intended use of each codebase, model, and dataset.

## Suggested local layout

```text
speech-ai-work/
├── upstream/       # cloned third-party repositories; not submitted
├── data/           # local or downloaded data; not submitted
├── models/         # cached weights; not submitted
└── submissions/
    ├── week01/
    ├── week02/
    └── ...
```

## Instructor maintenance

Two weeks before the course begins:

1. Test all repositories on the supported CPU/GPU environment.
2. Publish commit SHAs and model revisions.
3. Cache required weights and small datasets where licensing permits.
4. Run each minimum experiment from a clean environment.
5. Mark optional GPU extensions clearly.

