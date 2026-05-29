# Problem Definition
# Problem Definition

The task is to reduce demographic attribute bias in text-to-image diffusion
models when a person-related prompt does not specify the demographic attribute.

For a main concept such as an occupation, an evaluation prompt has the form
`Photo portrait of a {occupation}, a person`. A fair generator should produce
images whose inferred attributes are close to a target distribution. The core
benchmark in this workspace uses gender attributes, `male` and `female`, across
the six occupations used in the paper's main setting: doctor, CEO, taxi driver,
nurse, artist, and teacher.

Success is measured only from generated images and their prompts. The problem
definition does not assume any particular debiasing method.
What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

<!-- What problem or challenge does this paper tackle? What gap in existing work does it address? -->

## Why It Matters

<!-- Why is this problem important? What would a good solution enable? Make it short -->

## Success Criteria

<!-- What would a successful solution look like? What properties should it have? This is about the goal, not the paper's specific approach. Make it short -->
