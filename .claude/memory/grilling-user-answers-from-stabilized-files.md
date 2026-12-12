---
name: grilling-user-answers-from-stabilized-files
description: For grillings the user answers only from the files, after the agent declares them stabilized — fold late facts into the question file itself, keep numbering, then say it is final
metadata:
  type: feedback
---

Stated 2026-12-12 during the hiprc `import_as_cuda` grilling: "You are going
to update the grill files if necessary. I only wait on files stabilized then
answer them."

- Do not append addenda to a round's questions and expect them to be
  reconciled on screen: fold new facts and changed recommendations into
  `GRILL-R<N>-QUESTIONS.md` itself (precedent:
  `2026-10-04-rstsr-faer-py/GRILL-R1-QUESTIONS.md`, "re-prompted after
  fact-finding"), keep the question numbering stable, and say in the file
  header that it is stabilized.
- Tell the user explicitly when the file is final. They then answer by editing
  `GRILL-R<N>-ANSWERS.md`, usually tersely by question number ("Q2/4/6: okay").
- Finish fact-finding before stabilizing a round where possible; answers that
  arrive on screen go into the next round's questions file as background.
