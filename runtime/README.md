# Runtime environments

One directory per runtime profile. Two are offered:

| Profile | For |
|---|---|
| `torch2.14-transformers5.16` | The default. torch 2.14 and transformers 5.16, which load the Qwen3-VL and LLaVA-NeXT-Video families. |
| `torch2.4-transformers4.44` | The original. Kept because submissions may name it; transformers 4.44 cannot load anything newer than mid-2024. |
 A profile is the environment every submission
that names it executes in: the validator provisions it, binds it read-only into
the sandbox, and runs its interpreter. A miner names a profile and contributes
nothing to it.

```
runtime/<profile>/requirements.txt   direct dependencies, reviewed by hand
runtime/<profile>/requirements.lock  full transitive pin, generated
```

`constants.RUNTIME_PROFILES` pins the SHA-256 of the **lock**. That pin is what
makes a round comparable: two validators that verify against the same digest
installed the same packages, and `scripts/provision_runtime.py --check` asks the
provisioned interpreter what it actually has rather than trusting the build.

```bash
python scripts/provision_runtime.py            # build it, then verify it
python scripts/provision_runtime.py --check     # verify only
```

Regenerating a lock changes what already-committed submissions would execute in,
so it takes a **new profile name**, never an edit in place. See
`docs/operations/runtime-environment.md`.

## What this pins, and what it does not

The lock covers every Python package and the interpreter's minor version. It
does not cover the C libraries underneath (libc, ffmpeg, the NVIDIA driver) so
two validators on the same lock and different distributions run the same
libraries on different foundations. Through spec 5 a container image digest
covered the whole userland; this does not, and the difference is real.

What stands in its place: the check runs against the installed environment, so
drift after provisioning is caught, and the environment digest is recorded in
every round record, so two validators that disagree about a submission can be
shown to have disagreed about their environments, from the published record
alone, months later.
