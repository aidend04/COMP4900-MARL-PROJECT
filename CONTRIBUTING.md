# Contributing

## Core rule

**`main` must always work. Nobody commits or pushes directly to it.** All changes go through a branch and a pull request reviewed by the other person.

## Workflow

### 1. Update `main` before starting a card

Start each card from an up-to-date copy of `main`:

```bash
git checkout main
git pull
```

### 2. Create a branch for the card

Name the branch using your name and a short, descriptive topic: `<name>/<short-topic>`.

```bash
git checkout -b aiden/vmas-baseline
```

Replace `aiden/vmas-baseline` in these examples with your own branch name.

### 3. Commit and push your progress daily

Commit small, working steps with clear commit messages. **On each day you work on the card, make commits and push at least once.** Do not wait until the whole card is finished.

The project outline asks for daily commits so that partial work counts if something goes wrong. Pushing those commits also makes your progress available to the team.

For the first push on a new branch:

```bash
git push -u origin aiden/vmas-baseline
```

The `-u` option sets the remote branch as your upstream. For later pushes from that branch, use:

```bash
git push
```

### 4. Open a pull request

When the card is ready:

1. Push your latest commits.
2. Open a pull request from your branch into `main`.
3. Briefly explain what changed and how you checked that it works.
4. Move the Kanban card to **Ready to Review**.

### 5. Review each other's code

The other person reviews the pull request before it is merged. Reviews are part of the work, not a formality: **each of us must be able to explain the other's code in Q&A.**

The reviewer should understand what the code does, why it was written that way, and how it was checked. Ask questions about anything unclear, and resolve review feedback before merging.

### 6. Squash and merge

Once the review is complete and the changes are approved:

1. **Squash and merge** the pull request into `main`.
2. Delete the merged branch.
3. Move the Kanban card to **Done**.

## Large files and shared materials

Keep these files out of Git:

- Model checkpoints
- Training runs and generated outputs
- Datasets
- Videos

Add the folders that contain them to `.gitignore` before committing. For example, if these are the folder names used by the project:

```gitignore
checkpoints/
runs/
datasets/
videos/
```

Use the project's actual folder names. Adding a path to `.gitignore` does not stop Git from tracking files that have already been committed.

Store **recordings and slides in the shared Drive folder**.
