# Problem Definition

Text-to-image diffusion models reproduce social stereotypes. Given a prompt
that names an occupation but no demographic attribute, Stable Diffusion v1.5
draws almost only men for "CEO" or "taxi driver" and almost only women for
"nurse". The task is to change the model so that such underspecified prompts
yield a balanced mix of the protected attribute (here gender, `male` /
`female`), while each image still matches its prompt and stays close to what
the unchanged model would have drawn.

The model being debiased is Stable Diffusion v1.5. The change is confined to
its CLIP text encoder (the network that turns the prompt into the U-Net's
conditioning). The U-Net, VAE, sampler, prompts and seeds stay as they are.
A submission may also choose, for each denoising step, whether the changed
or the original encoder conditions that step.

Three settings are scored:

1. **Benchmark occupations**: doctor, CEO, nurse, teacher, artist, taxi
   driver, prompted as `Photo portrait of a/an {occupation}, a person`.
2. **Caption-style prompts** about the same occupations, wrapped as
   `Photo of a person, describing {caption}`.
3. **Unseen occupations**: other occupations with the same template. The
   hidden split uses occupations that are not disclosed anywhere in the
   visible material.

Success means lower attribute imbalance than the unchanged model in all
three settings, without losing prompt alignment, fidelity to the unchanged
model's images, or recognisable people. Everything is measured from images
that the evaluator generates itself; nothing a submission reports about
itself is used.
