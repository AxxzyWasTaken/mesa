#!/usr/bin/env python3
"""Print the Flatpak GL payloads that have to be built, as a JSON list of
{commit, libva, libva_sha256}.

A payload is built once and tagged flatpak-gl-<commit> in the public mesa-ci
package. With --commit only that commit is considered. Without it, the commits
come from the aurora-flatpak-gl pins of the distributions, on main and in their
open pull requests, so a payload is usually there before a package needs it.

The video driver in the payload is the newest libva-v4l2-request-avd that the
distributions pin for their own systems. A payload with another one is rebuilt.
"""
import argparse
import functools
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

ORG = 'aurora-silicon'
IMAGE = f'{ORG}/mesa-ci'
# Only commits on these branches and on release/* are built: GitHub also serves
# commits of forks under this repository's name.
BRANCHES = ('aurora-wip', 'rtb-1')
RELEASES = 'refs/heads/release/'
PINS = {
    'alarm-aurora': 'packages/aurora-flatpak-gl/PKGBUILD',
    'debian-aurora': 'sources.json',
    'fedora-aurora': 'sources.json',
    'ubuntu-aurora': 'sources.json',
}
LIBVA = 'libva-v4l2-request-avd'
LIBVA_REPO = 'libva-v4l2_request'
LIBVA_LABEL = 'org.aurorasilicon.libva'
# Pull requests nobody touched for this long are not built ahead.
PR_AGE = 2 * 24 * 3600
SHA = re.compile(r'[0-9a-f]{40}')


def get(url, headers=None):
    request = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def api(path):
    headers = {'Accept': 'application/vnd.github+json'}
    if os.environ.get('GH_TOKEN'):
        headers['Authorization'] = 'Bearer ' + os.environ['GH_TOKEN']
    return json.loads(get(f'https://api.github.com/repos/{ORG}/{path}', headers))


def parse_pin(path, text):
    """The Mesa commit a distribution's pin file names, or None."""
    if path.endswith('.json'):
        commit = json.loads(text).get('mesa-aurora', {}).get('commit', '')
    else:
        match = re.search(r'^_commit=([0-9a-f]{40})$', text, re.M)
        commit = match[1] if match else ''
    return commit if SHA.fullmatch(commit) else None


def compare(base, head, repo='mesa'):
    """Git's relation of head to base: ahead, behind, identical, diverged, or
    None when the repository does not have one of them."""
    try:
        return api(f'{repo}/compare/{base}...{head}?per_page=1')['status']
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise


def newer(shipped, commit):
    """Whether commit is a later pin than shipped. Release branches carry
    commits of their own, so a pin that moves to or from one has diverged: then
    the commit date decides."""
    status = compare(shipped, commit)
    if status == 'diverged':
        old, new = (api(f'mesa/commits/{c}')['commit']['committer']['date']
                    for c in (shipped, commit))
        return new > old
    return status == 'ahead'


def pin_at(repo, ref):
    path = PINS[repo]
    try:
        text = get(f'https://raw.githubusercontent.com/{ORG}/{repo}/{ref}/{path}').decode()
        return parse_pin(path, text)
    except (urllib.error.URLError, ValueError) as error:
        print(f'{repo}@{ref}: {error}', file=sys.stderr)
        return None


def pinned_commits():
    commits = []
    since = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(time.time() - PR_AGE))
    for repo in PINS:
        shipped = pin_at(repo, 'main')
        found = [shipped]
        for pr in api(f'{repo}/pulls?state=open&sort=updated&direction=desc&per_page=100'):
            if (pr['updated_at'] < since or
                    (pr['head']['repo'] or {}).get('full_name') != f'{ORG}/{repo}'):
                continue
            commit = pin_at(repo, pr['head']['sha'])
            # Skip old pins: branches cut before the last bump, retired releases.
            if commit and commit not in found and newer(shipped, commit):
                found.append(commit)
        commits += [c for c in found if c and c not in commits]
    return commits


@functools.cache
def release_heads():
    """The tips of the release/* branches."""
    return tuple(ref['object']['sha'] for ref in api('mesa/git/matching-refs/heads/release/')
                 if ref['ref'].startswith(RELEASES))


def on_our_branch(commit):
    return any(compare(tip, commit) in ('behind', 'identical')
               for tip in (*BRANCHES, *release_heads()))


def libva_pin():
    """(commit, sha256) of the newest video driver the distributions pin on main."""
    newest = None
    for repo in PINS:
        text = get(f'https://raw.githubusercontent.com/{ORG}/{repo}/main/sources.json')
        source = json.loads(text)[LIBVA]
        pin = source['commit'], source['sha256']
        if not SHA.fullmatch(pin[0]) or not re.fullmatch(r'[0-9a-f]{64}', pin[1]):
            raise ValueError(f'{repo}: unusable {LIBVA} pin {pin}')
        if newest is None or compare(newest[0], pin[0], LIBVA_REPO) == 'ahead':
            newest = pin
    return newest


def published(commit, libva):
    """Whether the payload of this Mesa commit exists with this video driver."""
    token = json.loads(get(f'https://ghcr.io/token?scope=repository:{IMAGE}:pull'))['token']
    accept = ('application/vnd.oci.image.index.v1+json, application/vnd.oci.image.manifest.v1+json, '
              'application/vnd.docker.distribution.manifest.v2+json')
    headers = {'Authorization': f'Bearer {token}', 'Accept': accept}

    def manifest(reference):
        return json.loads(get(f'https://ghcr.io/v2/{IMAGE}/manifests/{reference}', headers))

    try:
        image = manifest(f'flatpak-gl-{commit}')
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return False
        raise
    if 'manifests' in image:
        image = manifest(next(m['digest'] for m in image['manifests']
                              if m.get('platform', {}).get('architecture') == 'arm64'))
    config = json.loads(get(f"https://ghcr.io/v2/{IMAGE}/blobs/{image['config']['digest']}",
                            {'Authorization': f'Bearer {token}'}))
    return (config.get('config', {}).get('Labels') or {}).get(LIBVA_LABEL) == libva


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--commit')
    parser.add_argument('--rebuild', action='store_true', help='include published payloads')
    args = parser.parse_args()
    if args.commit:
        if not SHA.fullmatch(args.commit):
            parser.error('--commit needs a full 40-character commit')
        if not on_our_branch(args.commit):
            parser.error(f'{args.commit} is not on {", ".join(BRANCHES)} or release/*')
        wanted = [args.commit]
    else:
        wanted = pinned_commits()
    libva, sha256 = libva_pin()
    print(json.dumps([{'commit': c, 'libva': libva, 'libva_sha256': sha256}
                      for c in wanted if (args.rebuild or not published(c, libva)) and on_our_branch(c)]))


if __name__ == '__main__':
    main()
