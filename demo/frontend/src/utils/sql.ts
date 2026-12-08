/** A small SQL tokenizer and formatter for display. No dependencies, SQLite flavored. */

export type TokenKind =
  | "keyword"
  | "function"
  | "string"
  | "number"
  | "comment"
  | "operator"
  | "quoted"
  | "ident"
  | "space"
  | "punct";

export interface Token {
  kind: TokenKind;
  text: string;
}

const KEYWORDS = new Set(
  `select from where group by order having limit offset join inner left right outer full cross natural on using as
  and or not in is null like glob between exists case when then else end distinct all union intersect except with
  recursive asc desc values insert update delete into set create table drop alter index view cast collate escape
  over partition window rows range preceding following unbounded current row filter true false`
    .split(/\s+/)
    .filter(Boolean),
);

const FUNCTIONS = new Set(
  `count sum avg min max abs round length lower upper substr substring trim ltrim rtrim replace coalesce ifnull
  nullif iif instr date time datetime julianday strftime typeof total group_concat printf random cast
  row_number rank dense_rank lag lead first_value last_value ntile`
    .split(/\s+/)
    .filter(Boolean),
);

const TOKEN_RE =
  /(\s+)|(--[^\n]*|\/\*[\s\S]*?(?:\*\/|$))|('(?:[^']|'')*'?)|("(?:[^"]|"")*"?|`[^`]*`?|\[[^\]]*\]?)|(\d+(?:\.\d+)?(?:e[+-]?\d+)?\b|\.\d+\b)|([A-Za-z_][A-Za-z0-9_$]*)|(<=|>=|<>|!=|==|\|\||[=<>+\-*/%])|([(),.;])|(.)/giy;

export function tokenize(sql: string): Token[] {
  const tokens: Token[] = [];
  TOKEN_RE.lastIndex = 0;
  let match: RegExpExecArray | null;
  while ((match = TOKEN_RE.exec(sql)) !== null) {
    const [text, space, comment, str, quoted, num, word, op, punct] = match;
    if (text === "") break;
    if (space) tokens.push({ kind: "space", text });
    else if (comment) tokens.push({ kind: "comment", text });
    else if (str) tokens.push({ kind: "string", text });
    else if (quoted) tokens.push({ kind: "quoted", text });
    else if (num) tokens.push({ kind: "number", text });
    else if (word) {
      const lower = word.toLowerCase();
      if (KEYWORDS.has(lower)) tokens.push({ kind: "keyword", text });
      else if (FUNCTIONS.has(lower) && /^\s*\(/.test(sql.slice(TOKEN_RE.lastIndex))) tokens.push({ kind: "function", text });
      else tokens.push({ kind: "ident", text });
    } else if (op) tokens.push({ kind: "operator", text });
    else if (punct) tokens.push({ kind: "punct", text });
    else tokens.push({ kind: "ident", text });
  }
  return tokens;
}

// Clauses that start a new line, longest first so "GROUP BY" wins over "GROUP".
const CLAUSES = [
  ["union", "all"],
  ["group", "by"],
  ["order", "by"],
  ["left", "outer", "join"],
  ["left", "join"],
  ["inner", "join"],
  ["cross", "join"],
  ["natural", "join"],
  ["select"],
  ["from"],
  ["where"],
  ["having"],
  ["limit"],
  ["join"],
  ["union"],
  ["intersect"],
  ["except"],
];
const INDENTED = new Set(["join", "left join", "left outer join", "inner join", "cross join", "natural join"]);

/**
 * Put the main clauses of a one-line query on their own lines, for reading.
 * Subqueries are indented by their depth. Strings and identifiers are untouched,
 * and keywords keep the case the model wrote them in.
 */
export function formatSql(sql: string): string {
  const tokens = tokenize(sql.trim()).filter((t, i, all) => {
    // Collapse whitespace; it is re-added below.
    return !(t.kind === "space" && (i === 0 || i === all.length - 1));
  });
  const words = tokens.map((t) => (t.kind === "keyword" ? t.text.toLowerCase() : null));
  let out = "";
  let depth = 0;
  const parenIsSubquery: boolean[] = [];
  const indent = (d: number) => "  ".repeat(Math.max(d, 0));

  for (let i = 0; i < tokens.length; i++) {
    const token = tokens[i];
    if (token.kind === "space") {
      if (!out.endsWith("\n") && !out.endsWith(" ") && !out.endsWith("(")) out += " ";
      continue;
    }
    if (token.text === "(") {
      // Is this the start of a subquery?
      let j = i + 1;
      while (j < tokens.length && tokens[j].kind === "space") j++;
      const sub = words[j] === "select" || words[j] === "with";
      parenIsSubquery.push(sub);
      out += "(";
      if (sub) depth++;
      continue;
    }
    if (token.text === ")") {
      const sub = parenIsSubquery.pop();
      if (sub) {
        depth--;
        out = out.trimEnd() + "\n" + indent(depth) + ")";
      } else {
        out = out.trimEnd() + ")";
      }
      continue;
    }

    let matched: string[] | null = null;
    if (token.kind === "keyword") {
      for (const clause of CLAUSES) {
        let j = i;
        let ok = true;
        for (const word of clause) {
          while (j < tokens.length && tokens[j].kind === "space") j++;
          if (words[j] !== word) {
            ok = false;
            break;
          }
          j++;
        }
        if (ok) {
          matched = clause;
          break;
        }
      }
    }

    if (matched) {
      const name = matched.join(" ");
      const first = out.trim() === "" || out.endsWith("(");
      const lead = INDENTED.has(name) ? indent(depth) + "  " : indent(depth);
      if (first) out = out.endsWith("(") ? out + "\n" + lead : lead;
      else out = out.trimEnd() + "\n" + lead;
      // Emit the clause's words with single spaces between them.
      let emitted = 0;
      while (emitted < matched.length) {
        const t = tokens[i];
        if (t.kind !== "space") {
          out += (emitted ? " " : "") + t.text;
          emitted++;
        }
        i++;
      }
      i--;
      continue;
    }
    if (token.text === "," || token.text === ")" || token.text === ";" || token.text === ".") {
      out = out.trimEnd() + token.text;
      continue;
    }
    if (out.endsWith(".")) {
      out += token.text;
      continue;
    }
    out += token.text;
  }
  return out.replace(/[ \t]+\n/g, "\n").trim();
}
