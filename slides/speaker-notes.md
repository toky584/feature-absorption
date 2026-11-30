# Speaker notes for the Feature Absorption deck

What to say on each of the 23 slides of `slides.pdf`. Two timings are given:
a 20-minute lecture (skip the slides marked "40 only") and a 40-minute
lecture that leaves time for questions and for a first look at the toy
notebook. Each slide's goal is given in italics; it is no longer printed
on the slide. Every number quoted below is on the slide; the slides read their
numbers from `slide-data.tex`, so if you rebuild the toy with another seed,
read the slide, not these notes.

Content licence: CC BY 4.0.

| Slide | Title | 20 min | 40 min |
|---|---|---|---|
| 1 | Title | 0:30 | 0:30 |
| 2 | The lesson in four parts | 0:30 | 1:00 |
| 3 | We give names to the parts of a model | 1:30 | 2:00 |
| 4 | More concepts than dimensions | 1:00 | 2:00 |
| 5 | A sparse autoencoder reads the directions back | 1:30 | 2:30 |
| 6 | The top-activation dashboard | 1:00 | 2:00 |
| 7 | What the price lambda does to one latent | 1:00 | 2:30 |
| 8 | Parent and child | 1:00 | 1:30 |
| 9 | Two ways to rebuild a child input | 2:00 | 3:00 |
| 10 | The same thing as a picture of directions | 1:00 | 1:30 |
| 11 | A small model where we know the truth | 1:00 | 2:00 |
| 12 | The parent latent goes silent, child by child | 1:30 | 2:30 |
| 13 | Why the dashboard still looks clean | 1:30 | 2:30 |
| 14 | The standard quality scores do not see it | 40 only | 2:00 |
| 15 | A partial fix: Matryoshka training | 1:30 | 2:30 |
| 16 | A real SAE that anyone can open | 40 only | 1:30 |
| 17 | Two directions per latent | 40 only | 2:00 |
| 18 | Testing a real parent and child | 1:30 | 2:30 |
| 19 | Two checks that use the model itself | 40 only | 2:00 |
| 20 | Your task: try to prove a name wrong | 1:30 | 2:30 |
| 21 | What you can run with what you have | 0:30 | 1:00 |
| 22, 23 | Glossary, reading | leave on screen | leave on screen |

## Part 0: why this matters

**1. Title.** Say the title in plain words: "Today we look at a way in
which a tool for looking inside language models can mislead us, and at how
to catch it." The toy runs on any CPU, the real model part on a
free Colab T4.

**2. Roadmap.** *Goal: know where we are going and what you will be able to do at the end.* Read the four boxes, one sentence each. Then the two lines under them:
after the lecture the learners practise with a worksheet on paper and two
notebooks, and at the end they can explain why absorption happens, measure
it in a small model, say what the partial fix costs, and design a test that
could prove a unit's name wrong. Mention that every indigo word is defined
where it appears and on slide 22.

**3. Names.** *Goal: see what is at stake before any mathematics.* Walk along the arrows. Researchers take the numbers inside a
model, split them into thousands of units, and give each unit a name by
looking at examples. People then use those names to explain answers, to
look for unwanted behaviour and to steer the model. Ask the room: "If a
unit is called 'animal names', what do you expect it to do on the word
cat?" Keep their answer for slide 18.

## Part 1: background

**4. Directions.** *Goal: understand why a concept is a direction and not a single neuron.* The picture shows seven arrows in a flat plane: more
concepts than dimensions. The model has the same problem with thousands of
dimensions and many more concepts. Its solution is to give each concept a
direction and to accept a little overlap. Stress the last point: this only
works because few concepts are present at once.

If asked where the 0.20 comes from: the cosine of two random directions is
positive or negative with equal chance, so its average is 0; the number on
the slide is the average of its size, |cos|. A random direction spreads its
length over d axes, so about 1/sqrt(d) of it lies along any one direction,
another random direction included: 0.25 for d = 16, and the exact average of
|cos| is 0.20 (about sqrt(2/(pi d)) for large d). It falls to about 0.03 at
d = 768. Consequence for the toy: in 16 dimensions a cosine of 0.2 is chance
level, not a sign that two directions are related.

**5. Sparse autoencoder.** *Goal: know what a sparse autoencoder and a latent are.* Follow the diagram left to right. The middle box
is the important one: many latents, nearly all at zero, a few tall bars.
Then read the two aims under the formula aloud. Spend time on lambda: it is
a price paid for every unit of activation. Tell them that this price is the
cause of everything in part 2.

**6. Dashboard.** *Goal: know what a dashboard shows, and what it cannot show.* This is how a latent gets its name: look at the inputs
where it is strongest. The sentences on the slide are invented for the
drawing. Ask: "What can this list never show you?" The answer is on the
slide: the inputs where the latent should have fired and did not.

**7. One latent.** *Goal: see that the penalty switches weak activations off and shrinks the rest.* Read the graph before the formula. Dashed line: with no
price, the latent would learn exactly what is needed. Indigo line: with the
price, weak activations are switched off and strong ones come out smaller
by half of lambda. The worksheet (section B) derives the formula; do it at
the board in the 40-minute version. The one idea to keep: training prefers
less total activation. If asked about newer SAEs: top-k and JumpReLU remove
the shrinkage but still prefer fewer active latents, so the rest of the
lesson applies to them too.

## Part 2: the mechanism

**8. Parent and child.** *Goal: fix the vocabulary used for the rest of the lesson.* Give both examples. "Short" starts with S; a cat
is an animal. The key fact is that the child never appears without the
parent.

**9. Two ways.** *Goal: see why training prefers to merge the parent into the child.* This is the central slide; go slowly. Left: the honest
solution, two latents each at 1, total 2. Middle: one latent that holds
both, at the square root of 2, about 1.41. Both rebuild the input exactly,
so the first aim cannot tell them apart. The second aim can: the merged one
is cheaper. Then read the last sentence: for this to work the parent latent
has to keep quiet on those inputs. Ask them to predict what the parent
latent's dashboard will look like. The arithmetic assumes two directions of
length 1 at right angles, so that child plus parent has length square root
of 2; in the toy the directions are only nearly at right angles.

**10. Directions.** *Goal: see the same merge as a change of direction.* The same story as geometry. Left, the truth. Right, the
child latent has rotated towards the parent and the parent latent is now
"parent except this child". Give the name: feature absorption.

## Part 3: measure it

**11. Toy.** *Goal: understand the experiment before reading its results.* We build a small world in which we know the answer: one
parent, four children, nineteen unrelated concepts, in 16 dimensions. We
train an SAE on it in a few seconds. Define recall with the bold question
on the slide. Read the footer: concepts here are either off or fully on,
so the effect looks sharper than in a real model.

**12. Main result.** *Goal: read the main measurement of the lesson.* Read the dashed line first: with no child around, the
parent latent finds the parent most of the time. Then the bars: with child
1, 2 or 3 it nearly never fires, with child 4 it mostly does. Ask: "Could
you have guessed which children from the name of the latent?" No.

**13. Dashboard.** *Goal: see why reading top examples cannot reveal absorption.* Left grid: what the data really contains. Right grid:
what the dashboard of the broken latent shows. The dashboard is clean
because the latent is silent on the child inputs, so they never enter its
top list. Read the footer: only labelled examples reveal it.

**14. Scores (40 only).** *Goal: know why a good score is not evidence of a trustworthy latent.* Each point is an SAE. The curve is the usual
trade between sparsity and accuracy and it looks healthy. The indigo numbers
are the recall on child inputs: they go from about a half to zero along the
same curve.

**15. Matryoshka.** *Goal: know the fix used in practice, how much it helps and what it costs.* Explain the nested dolls idea in one sentence, then
read the table. Recall on child inputs rises a lot, one child is still
partly missed, and the reconstruction error goes up. "Reduced, not removed,
and not free." Mention hedging only if asked; it is in the footer.

## Part 4: a real model

**16. Gemma Scope 2 (40 only).** *Goal: know what the second notebook loads and why it needs no account.* A real, public SAE. Say clearly that the
SAE weights need no account, and only the language model asks for a
licence. Use the small graph to define JumpReLU and link it back to slide
7: no shrinkage here.

**17. Two directions (40 only).** *Goal: know which direction detects a concept and which one writes it.* Every latent has a direction that detects
and a direction that writes. The histogram shows they are far from equal.
Practical rule: to steer, use the decoder direction.

**18. Real test.** *Goal: see what an honest test of two named latents looks like.* Return to the question from slide 3. Read the
prediction, then the table. "Animal names" missed half of the cat
sentences. "Cats" did not fire at all. Be honest about the size: twelve
sentences and two latents. It shows the shape of the problem; it does not
measure how often it happens.

**19. Two checks (40 only).** *Goal: know what delta-loss and steering tell you, and what they do not.* Delta-loss tells you the SAE kept what the
model needs. It is a storage check, like L0. Steering tests a name by its
effect: it works in a narrow range of strength and breaks beyond it. Read
the last sentence: we use steering to test names, and the two papers in the
footer explain why not for control.

**20. Task.** *Goal: leave with a method you can apply to any named latent.* Read the five steps. Spend the time on step 3: one input
where the concept appears in an unusual form, one where the usual form
appears without the concept. Give our own example from the footer; the same latent also fired on a
sentence with no weather at all. The worksheet has a version of the task
that needs no computer. Say
that a name proved wrong is a good result.

**21. Routes.** *Goal: choose the route that fits your computer and your time.* Point each learner to a row of the table. Nothing costs
money. One script builds the student and the solution notebooks, so the
answers always match the exercises.

**22 and 23.** Leave the glossary on screen during questions. The links on
slide 23 are clickable in the PDF.

## Questions that come up

- **Is absorption a narrow problem?** It is one failure of one tool, but
  that tool (the SAE) is the most used way to name what is inside a model,
  and the lesson generalises: a clean list of top examples is not evidence
  that a unit detects a concept everywhere.
- **Does the toy prove anything about real models?** No. It shows the
  mechanism where the truth is known. The evidence for real models is the
  paper by Chanin et al.; slide 18 only shows the same shape on one pair.
- **Has Matryoshka training solved it?** It reduces it, at a cost. Gemma
  Scope 2 uses it, and slide 18 still finds a gap.
- **Why not look at more dashboard examples?** Because the failure is a
  silence. No number of examples where the latent fires can show where it
  failed to fire.
