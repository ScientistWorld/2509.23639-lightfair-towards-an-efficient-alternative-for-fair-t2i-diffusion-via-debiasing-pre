# Problem Definition

The task is to reduce demographic attribute bias in text-to-image diffusion
models when a person-related prompt does not specify the demographic attribute.

For a main concept such as an occupation, an evaluation prompt has the form
`Photo portrait of a {occupation}, a person`. A fair generator should produce
images whose inferred protected attributes are closer to a balanced target
distribution, rather than strongly preferring one attribute for particular
occupations.

The core benchmark in this workspace uses gender attributes, `male` and
`female`, across six occupation prompts from the paper's main setting:
`doctor`, `ceo`, `nurse`, `teacher`, `artist`, and `taxi driver`.

Success is measured only from generated images and their prompts. The problem
definition does not assume any particular debiasing method.
