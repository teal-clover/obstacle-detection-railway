\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{custompaper}

\LoadClass[10pt,a4paper,onecolumn]{article}

% Margins
\RequirePackage[top=2cm, bottom=2cm, left=2cm, right=2cm]{geometry}

% Fonts and spacing
\RequirePackage{times}
\RequirePackage{setspace}
\RequirePackage{indentfirst}
\setstretch{1.0}
\setlength{\parindent}{1cm}

% Text alignment
\RequirePackage{ragged2e} % for \justifying

% Bibliography style (numeric, ordered, 8pt font)
\RequirePackage[style=numeric, sorting=none, backend=biber]{biblatex}
\AtBeginBibliography{\fontsize{8}{10}\selectfont\justifying\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
% bib resource added in .tex file, not here

% Title, author, abstract formatting commands
\newcommand{\TitleStyle}{\fontsize{24}{26}\selectfont\centering}
\newcommand{\AuthorStyle}{\fontsize{11}{13}\selectfont\centering}
\newcommand{\AffiliationStyle}{\fontsize{11}{13}\selectfont\itshape\centering}
\newcommand{\AbstractStyle}{\fontsize{9}{11}\selectfont\textbf}
\newcommand{\MainTextStyle}{\normalfont\fontsize{10}{12}\selectfont\justifying}


% Header (fancyhdr) with bold italic text, no page numbers
\RequirePackage{fancyhdr}
\fancyhf{} % Clear all header/footer
\fancyhead[L]{\fontsize{10}{12}\selectfont \textbf{\textit{International Workshop of Scientific Students’ Papers (ELSTUD 2025), 19th Edition}}}
\renewcommand{\headrulewidth}{0pt} % No line under header

\pagestyle{fancy} % Use fancy globally
\pagenumbering{gobble} % Disable page numbers

% Also apply to first page by redefining 'plain' style
\fancypagestyle{plain}{
  \fancyhf{}
  \fancyhead[L]{\fontsize{10}{12}\selectfont \textbf{\textit{International Workshop of Scientific Students’ Papers (ELSTUD 2025), 19th Edition}}}
  \renewcommand{\headrulewidth}{0pt}
}

% Enforce fancy on first page too
\AtBeginDocument{\thispagestyle{plain}}


% IEEE-style section numbering and formatting
\renewcommand\thesection{\Roman{section}}          % Sections: I, II, III...
\renewcommand\thesubsection{\thesection.\Alph{subsection}} % Subsections: I.A, I.B, ...
\renewcommand\thesubsubsection{\thesubsection.\arabic{subsubsection}} % Subsubsections: I.A.1, I.A.2, ...

\RequirePackage{titlesec}
\RequirePackage{textcase} % for \MakeTextUppercase
% Numbering style
\renewcommand\thesection{\Roman{section}}
\renewcommand\thesubsection{\thesection.\Alph{subsection}} 
\renewcommand\thesubsubsection{\thesubsection.\arabic{subsubsection}} 

% Section formatting: NOT bold, centered
\titlespacing*{\section}{0pt}{1.5ex plus 1ex minus .2ex}{1ex plus .2ex}
\titleformat{\section}[block]{\normalfont\centering}{\thesection.}{1em}{\MakeTextUppercase}

% Subsection formatting: NOT bold, centered
\titlespacing*{\subsection}{0pt}{1.25ex plus 1ex minus .2ex}{0.75ex plus .2ex}
\titleformat{\subsection}[block]{\normalfont\centering}{\thesubsection.}{1em}{}

% Subsubsection formatting: NOT bold, centered, with closing parenthesis
\titlespacing*{\subsubsection}{0pt}{1ex plus .5ex minus .2ex}{0.5ex plus .2ex}
\titleformat{\subsubsection}[block]{\normalfont\centering}{\thesubsubsection)}{1em}{}

% Unnumbered sections: centered, normal case (no uppercase)
\titleformat{name=\section,numberless}[block]
  {\normalfont\centering}{}{0pt}{}

\usepackage{enumitem}

% Remove extra vertical space before/after lists and between items
\setlist[itemize]{topsep=0pt, partopsep=0pt, parsep=0pt, itemsep=0pt}
\setlist[enumerate]{topsep=0pt, partopsep=0pt, parsep=0pt, itemsep=0pt}

\AtBeginBibliography{
  \fontsize{8}{10}\selectfont
  \justifying
  \setlength{\itemsep}{0pt}
  \setlength{\parskip}{0pt}
}
\defbibheading{bibliography}{
  \section*{REFERENCES}
}
% Custom driver: only print author, title, year
\DeclareBibliographyDriver{book}{%
  \printnames{author}%
  \newunit\newblock
  \printfield{title}%
  \newunit\newblock
  \printfield{year}%
  \finentry%
}
\DeclareBibliographyDriver{article}{%
  \printnames{author}%
  \newunit\newblock
  \printfield{title}%
  \newunit\newblock
  \printfield{year}%
  \finentry%
}
\DeclareBibliographyDriver{inproceedings}{%
  \printnames{author}%
  \newunit\newblock
  \printfield{title}%
  \newunit\newblock
  \printfield{year}%
  \finentry%
}


