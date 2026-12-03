#import "template.typ": template
#import "frontmatter.typ": acknowledgements, abstract
#import "short-captions.typ": short-captions

#show: template.with(
  title: [World Models for Longitudinal Glioma MRI],
  authors: (
    (name: "Adithya Nair", reg: "BL.EN.U4AID23002"),
    (name: "Avighna Reddy Katipally", reg: "BL.EN.U4AID23005"),
  ),
  programme: [ARTIFICIAL INTELLIGENCE AND DATA SCIENCE],
  school: [AMRITA SCHOOL OF ARTIFICIAL INTELLIGENCE, BENGALURU],
  report-date: [November 2026],
  department: [Dept. of CSE, ASAI, Bengaluru],
  acknowledgements: acknowledgements,
  abstract: abstract,
  short-captions: short-captions,
  references: include "references.typ",
)

#include "chapters/chapter1.typ"
#pagebreak(weak: true)
#include "chapters/chapter2.typ"
#pagebreak(weak: true)
#include "chapters/chapter3.typ"
#pagebreak(weak: true)
#include "chapters/chapter4.typ"
#pagebreak(weak: true)
#include "chapters/chapter5.typ"
#pagebreak(weak: true)
#include "chapters/chapter6.typ"
#pagebreak(weak: true)
#include "chapters/chapter7.typ"
#pagebreak(weak: true)
#include "chapters/chapter8.typ"
