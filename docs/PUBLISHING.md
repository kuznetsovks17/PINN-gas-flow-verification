# Repository publication and attribution

The public repository is [kuznetsovks17/PINN-gas-flow-verification](https://github.com/kuznetsovks17/PINN-gas-flow-verification). Repository creation and publication use the `kuznetsovks17` GitHub account. Both Git author and committer are explicitly assigned to that same account.

For further commits in a local checkout, set the repository-local identity before committing:

```bash
git config --local user.name kuznetsovks17
git config --local user.email 210721833+kuznetsovks17@users.noreply.github.com
git log --format='%h %an <%ae> | %cn <%ce>' main
```

The following notes describe preparing an independent distribution or fresh repository.

1. Extract the distribution ZIP. Open the `jiip-verification` directory; it is the repository root.
2. Review the license/citation note in `README.md` and add the author-approved metadata when available.
3. Create an empty GitHub repository with the desired name and visibility, then add these files. Include the hidden `.github`, `.gitignore`, and `.gitattributes` entries.

For a local Git workflow:

```bash
git init -b main
git add .
git status
git commit -m "Add PINN inverse-verification code and reproducible inputs"
```

Connect the empty GitHub repository using the remote URL GitHub supplies, then push `main`. Credentials are never part of the distributed files. Publication requires authentication as the intended repository owner; configuring a Git author alone does not change the authenticated GitHub account.

`build/`, `runs/`, and `external_data/` are ignored. Essential numerical input arrays are tracked. Large outputs from future experiments can be distributed with a tagged data release instead of adding every generated trajectory to Git history.

The largest retained input is below GitHub's normal per-file limits; this distribution does not require Git LFS. GitHub's current size rules are documented at https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github .

The supplied Actions workflow uses read-only repository permissions and tests compact reproduction. It does not run the expensive inverse/FEM campaigns or publish results.
