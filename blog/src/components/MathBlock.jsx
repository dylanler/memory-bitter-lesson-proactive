import React from 'react'
import katex from 'katex'

export default function MathBlock({ tex, display = false, className = '' }) {
  const html = katex.renderToString(tex, {
    displayMode: display,
    throwOnError: false,
  })
  return (
    <span
      className={className}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  )
}
