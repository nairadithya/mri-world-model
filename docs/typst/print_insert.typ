#import "template.typ": template

#show: template.with(
  front-matter: false,
  report-date: [November 2026],
  department: [Dept. of CSE, ASAI, Bengaluru],
  unnumbered-titles: (
    [Frozen-state forecasting: scores],
    [Frozen-state forecasting: paired comparisons],
    [Nonempty-core uncertainty: coverage],
    [Nonempty-core uncertainty: interval width],
  ),
)

#include "supplement-content.typ"
