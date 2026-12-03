#import "codelst.typ": sourcecode, code-frame

#let codelst-sourcecode = sourcecode
#let sourcecode = codelst-sourcecode.with(
  frame: code-frame.with(fill: white.transparentize(100%)))

#let l(t) = { set text(size: 16pt); set par(spacing: 24pt); t }
#let s(t) = { set text(size: 14pt); set par(spacing: 24pt); t }

#let authors-table(authors) = table(
    columns: (auto, auto),
    column-gutter: 2em,
    row-gutter: 12pt,
    stroke: none,
    align: left,
    ..authors.map(a => ([#a.reg], [#a.name])).flatten()
)

#let first-page(title, authors) = {
  align(center, {     
    l[*#title*]
    s[A PROJECT REPORT]
    l[_*Submitted by*_]
    l[#authors-table(authors)]
    l[_*in partial fulfillment for the award of the degree of*_]
    l[*BACHELOR OF TECHNOLOGY*]
    s[IN]    
    s[COMPUTER SCIENCE AND ENGINEERING]
    image("image.png", width: 5.53cm)
    s[AMRITA SCHOOL OF COMPUTING, BENGALURU]
    l[AMRITA VISHWA VIDYAPEETHAM]
    s[BENGALURU 560 035]
    s[DECEMBER 2026]
  })
}


#let acknowledgements = {
  [
    = Acknowledgements
    
    The satisfaction that accompanies successful completion of any task would be incomplete without mention of people who made it possible, and whose constant encouragement and guidance have been source of inspiration throughout the course of this project work.
    
    We offer our sincere pranams at the lotus feet of *"AMMA", MATA AMRITANANDAMAYI DEVI* who showered her blessing upon us throughout the course of this project work.
    
    We owe our gratitude to *Prof. Manoj P*., Director, Amrita Vishwa Vidyapeetham Bengaluru Campus. We would like to place our heartfelt gratitude to *Dr. Gopalakrishnan E.A.*, Principal, Amrita School of Computing and Amrita School of Artificial Intelligence, Bengaluru for his valuable support and inspiration.
    
    	It is a great pleasure to express our gratitude and indebtedness to our project guide *Dr. Vineetha Jain K. V.*, Vice Chairperson and Assistant Professor (Sl. Gd.), Department of Computer Science and Engineering, Amrita School of Computing, Bengaluru for her valuable guidance, encouragement, moral support, and affection throughout the project work.
     
    	We would like to express our gratitude to project panel members for their suggestions, encouragement, and moral support during the process of project work and all faculty members for their academic support. Finally, we are forever grateful to our parents, who have loved, supported and encouraged us in all our endeavors.
  ]
}

#let template(
  title: [],
  authors: (),
  abstract: [],
  body) = {

  set page(paper: "a4")
  set page(margin: (left: 4cm, top: 3.5cm, right: 3cm, bottom: 3cm))
  set text(size: 12pt, font: "Times New Roman", hyphenate: false)
  set par(justify: true, spacing: 24pt, leading: 1em)

  let skip-number = ([Acknowledgements], [Table of Contents], [References], [Abstract], [List of Figures], [List of Tables])

  set heading(numbering: "1.")
  set figure(numbering: n => {
    numbering("1.1", counter(heading).get().first(), n)
  })
  show figure.where(kind: raw): set figure(kind: image)
  set table.cell(breakable: false)
  show table.cell: set par(justify: false, first-line-indent: 0pt)

  show heading: it => {
    set text(size: 14pt)
    set par(first-line-indent: 0cm)
    // set align(center)
    block(sticky: true, breakable: false,
      [#context counter(heading).display().trim(".") #it.body])
  }

  show heading.where(level: 1): it => {
    if it.body not in skip-number {
      counter(figure.where(kind: image)).update(0)
      counter(figure.where(kind: raw)).update(0)
      counter(figure.where(kind: table)).update(0)
    }
    set align(center)
    set text(size: 16pt)

    block(sticky: true, breakable: false, {
      if (it.body not in skip-number) {
        [CHAPTER - #context counter(heading).display().trim(".")]
      }
      linebreak()
      upper(it.body)
      v(1em)
    })
  }

  show figure.caption: it => {
    [#it.supplement #context it.counter.display(it.numbering, at: it.location()): #it.body]
  }

  first-page(title, authors)
  pagebreak()


  counter(page).update(1)
  set page(numbering: "i")
  
  acknowledgements
  pagebreak()

  show raw.where(block: true): set par(leading: 0.5em)
  show figure.where(kind: table).or(figure.where(kind: raw)): set block(breakable: true)

  [= Abstract]
  abstract
  pagebreak()

  {
    show outline.entry: it => {
      set par(justify: false, first-line-indent: 0pt)
      let e = numbering("1.", ..counter(heading).at(it.element.location())).trim(".")
      let heading-text = if it.body() in skip-number {
        upper(it.body())
      } else if it.level == 1 {
        [CHAPTER #e -- #upper(it.body())]
      } else {
        [#e #upper(it.body())]
      }
      link(it.element.location(), block(
        inset: (left: (it.level - 1) * 2em),
        grid(
          columns: (1fr, auto),
          column-gutter: 0.5em,
          align: (left, right),
          heading-text,
          it.page(),
        ),
      ))
    }

    [= Table of Contents]
    align(right, text(size: 14pt)[*Page No.*])
    outline(title: none)
  }
  pagebreak()

  let figures-outline(figures) = context {
    set par(leading: 0.6em)
    table(
      columns: (auto, 0.5cm, 1fr, 1cm, auto),
      row-gutter: 4pt,
      stroke: none,
      ..figures().map(fig => {
        let number = fig.caption.counter.display(fig.caption.numbering, at: fig.location())
        
        ([#number], [],
        fig.caption.body, [],
        [#counter(page).display(at: fig.location())]).map(it => link(fig.location(), it))
      }).flatten()
    )
  }

  [= List of Figures]
  show figure: set figure(supplement: [Fig.])
  show figure.caption: set text(weight: "bold")
  figures-outline(() => query(figure).filter(it => it.kind != table))
  pagebreak()
  
  [= List of Tables]
  show figure.where(kind: table): set figure(supplement: [Table])
  figures-outline(() => query(figure.where(kind: table)))

  pagebreak()

  counter(page).update(1)
  set page(numbering: "1")

  set page(header: context {
    let chapters = query(heading.where(level: 1)).filter(it => it.location().page() <= here().page())
    let the-heading = {
      if (chapters.len() == 0) {
        none
      } else {
        let first = chapters.find(it => it.location().page() == here().page())
        if (first != none) { first } else { chapters.last() }
      }
    }
    if (the-heading != none) {
      the-heading.body
      h(1fr)
      datetime.today().display("December [year]")
    }
  }, footer: context {
    [Dept. of CSE, ASC, Bengaluru]
    h(1fr)
    [Page | #counter(page).display()]
  })

  counter(heading).update(0)
  
  body

  pagebreak()

  bibliography("refs.bib", title: "References")
}
