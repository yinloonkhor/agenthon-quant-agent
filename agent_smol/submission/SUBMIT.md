# Submitting agent_smol to Track 1 (Final)

A Track 1 upload is a zip with two files: `submission.json` (a sealed descriptor that names a public image by its
digest) and `team-claim.json` (a proof made from your Team Key). The image itself goes to a public registry, here
Docker Hub. Nothing here stores the Team Key or a registry password, and the zips are kept out of git.

Commands are for Git Bash on Windows, run from the folder that holds `agent_smol/`. `<user>` is the Docker Hub user
(mine: `yinloonkhor`); `<N>` is the website team number.

## 1. Build the image

The base image `finance-bench-sandbox:latest` must exist locally (built once from the competition repo's
`docker/sandbox.Dockerfile`). The image must be linux/amd64, carry the label `qfbench2.interface_version="2.0"` (the
Dockerfile sets it) and declare no `VOLUME`.

```bash
docker build --platform linux/amd64 -t <user>/t1-smol:v09 agent_smol
```

## 2. Test it (offline, no model calls)

```bash
MSYS_NO_PATHCONV=1 docker run --rm -v "$(pwd -W)/agent_smol:/agent" -w /agent --entrypoint python \
  <user>/t1-smol:v09 -m pytest -q -p no:cacheprovider tests
```

Then run one or more practice units with the built image under the platform's settings (read-only root, user
65534, a 64 MB `/tmp`, the task at `/input`, outputs at `/app/output`) and score them with the unit's checks.

## 3. Push and make sure it is public

```bash
docker login -u <user>
docker push <user>/t1-smol:v09        # the last line prints  v09: digest: sha256:<64 hex>
```

Docker Hub > Repositories > `t1-smol` > Settings > Visibility: **Public**. Check it pulls without your login:
`docker logout && docker pull docker.io/<user>/t1-smol@sha256:<64 hex>`.

## 4. Write the Final descriptor

With Python >= 3.13 and `qfbench2-common` v2.5.1 (or in a `python:3.13` container):

```bash
python agent_smol/submission/make_descriptor.py --digest sha256:<64 hex> --repository <user>/t1-smol \
  --phase final --out agent_smol/submission/final/submission.json
```

`--phase final` sets `competition_id: agenthon2026-coding-final` and `phase: final`; the script fills in
`registry: docker.io`, the House model row and the MIT licence, validates the result with the toolkit's parser and
writes it without `team_id` (packing adds it).

## 5. Pack the zip (Linux; needs the Team Key)

`pack` refuses on Windows (it cannot check a key file's permissions), so run it in a Linux container. With `-it` it
asks for the Team Key at a hidden prompt; `--team-key-file` (a file holding only the key, mode 600) is the
non-interactive alternative.

```bash
MSYS_NO_PATHCONV=1 docker run -it --rm -v "$(pwd -W):/w" -w /w python:3.13 bash -c \
  'pip install -q --root-user-action=ignore "qfbench2-common @ git+https://github.com/Agenthon-2026/Agenthon2026-public@v2.5.1#subdirectory=common" \
   && qfbench2 submission pack --descriptor agent_smol/submission/final/submission.json --team-number <N> \
      --out agent_smol/submission/final/submission.zip'
```

It prints the derived `team_id` and writes the zip (submission.json + team-claim.json). Before uploading, check: the
zip's `competition_id` and `phase` say final, its digest is the pushed one, `team-claim.json`'s
`descriptor_sha256` equals the SHA-256 of the zipped `submission.json`, and the image pulls without a login.

## 6. Upload

Upload the zip on the Track 1 CodaBench page, Final phase, from the team's designated account. **The Final allows
one upload** and closes 26 October 2026, 11:59 UTC. Keep the image public until results are out.

## After any change to the agent

Rebuild, push, and redo steps 4 and 5: the digest changes with every rebuild, and the descriptor and claim are bound
to it.
