# Submitting agent_smol to Track 1 (Development)

A Track 1 upload is a zip with two files: `submission.json` (a sealed descriptor that names a public image by its
digest) and `team-claim.json` (a proof made from your Team Key). The image itself goes to a public registry, here
Docker Hub. Steps 3, 4 and 7 need your own accounts; nothing here ever stores the Team Key or a registry password.

Paths below are from the repo root, `D:\Playground\track1-coding-public`, in Git Bash. Replace `<user>` with your
Docker Hub username throughout.

## 1. Build the image

The base image `finance-bench-sandbox:latest` must exist locally (built once from the repo's
`docker/sandbox.Dockerfile`).

```bash
docker build --platform linux/amd64 -t <user>/t1-smol:v02 agent_smol
```

## 2. Test it (optional, offline, no API)

```bash
MSYS_NO_PATHCONV=1 docker run --rm -v "$(pwd -W):/repo:ro" -w /repo/agent_smol/tests --entrypoint python \
  <user>/t1-smol:v02 -m unittest test_helpers test_helpers_extra test_smol
```

## 3. Push to Docker Hub

Log in at the prompt (password or an access token from Docker Hub > Account settings > Personal access tokens);
do not put it on the command line.

```bash
docker login -u <user>
docker push <user>/t1-smol:v02
```

The last line of the push prints `v02: digest: sha256:<64 hex>`. Keep it.

## 4. Make sure the repository is public

Docker Hub > Repositories > `t1-smol` > Settings > Visibility: Public. A push creates the repository with your
account's default visibility, which may be private.

## 5. Check it pulls without your login

```bash
docker logout
docker pull docker.io/<user>/t1-smol@sha256:<64 hex>
```

If this fails, the repository is still private (step 4).

## 6. Write the descriptor

With Python >= 3.13 and `qfbench2-common` v2.5.1 installed:

```bash
python agent_smol/submission/make_descriptor.py --digest sha256:<64 hex> --repository <user>/t1-smol \
  --out submission.json
```

It fills in the Track 1 Development values, `registry: docker.io`, the House model row and the MIT licence,
validates the result with the toolkit's own parser, and writes it without `team_id` (step 7 adds it).

## 7. Pack the zip (Linux; asks for your Team Key without echo)

`pack` refuses on Windows (it cannot check the key's file permissions), so run it in a Linux container. `-it` gives it
a terminal for the hidden prompt. Replace `<N>` with your website team number.

```bash
MSYS_NO_PATHCONV=1 docker run -it --rm -v "$(pwd -W):/w" -w /w python:3.13 bash -c \
  'pip install -q --root-user-action=ignore "qfbench2-common @ git+https://github.com/Agenthon-2026/Agenthon2026-public@v2.5.1#subdirectory=common" \
   && qfbench2 submission pack --descriptor submission.json --team-number <N> --out submission.zip'
```

It prints the derived `team_id` and writes `submission.zip` (submission.json + team-claim.json). The key is used
only for the two derivations and is never written anywhere.

## 8. Upload

Upload `submission.zip` on the Track 1 CodaBench page from your team's designated account. Track 1 allows 1 upload
per day and 23 in total during Development (through 12 October 2026); a held or cancelled upload still counts.

## After any change to the agent

Rebuild, push, and redo steps 5 to 7: the digest changes with every rebuild, and the descriptor and claim are bound
to it.
