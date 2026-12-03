// Keep the source report's fixed reference numbering and clickable links.
#let report-cite(..keys) = {
  let entries = keys.pos().map(key => link(label(key), key.slice(3)))
  [\[#entries.join([, ])\]]
}
