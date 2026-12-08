import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import { probeAdapters, unloadAdapters } from './adapters.mjs';
import { MODES, defaultStateDir } from './config.mjs';
import { resolveTrustedBinary, resolveWindowsRunTarget } from './exec.mjs';
import { probeProcessParents, probeSystem } from './probe.mjs';
import { StateStore, appendAncestorLease, isPidAlive, parseAncestorLeases } from './state.mjs';
import { formatBytes, formatDuration } from './units.mjs';

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const matchesAny = (text, patterns) => (patterns || []).some((p) => String(text || '').toLowerCase().includes(String(p).toLowerCase()));

const NON_GPU_BINS = new Set([
  'git', 'gh', 'pip', 'pip3', 'pipx', 'npm', 'pnpm', 'yarn', 'brew', 'apt', 'apt-get', 'winget', 'choco',
  'make', 'cmake', 'ninja', 'meson',
  'curl', 'wget', 'tar', 'unzip', 'zip', 'gzip', 'gunzip', '7z',
  'code', 'vim', 'nvim', 'vi', 'nano', 'emacs', 'subl', 'notepad',
  'kill', 'pkill', 'killall', 'taskkill', 'pgrep', 'ps', 'top', 'htop', 'lsof', 'fuser',
  'stop-process', 'get-process',
  'grep', 'egrep', 'fgrep', 'rg', 'ripgrep', 'ag', 'ack', 'findstr', 'select-string',
  'sed', 'awk', 'jq', 'wc', 'sort', 'uniq', 'diff', 'cut', 'tr',
  'ls', 'dir', 'cat', 'type', 'head', 'tail', 'less', 'more', 'echo', 'printf',
  'write-output', 'write-host', 'get-content', 'set-content', 'get-childitem', 'get-item', 'test-path', 'select-object', 'format-table',
  'test', '[', '[[', 'stat', 'file', 'basename', 'dirname', 'realpath', 'readlink', 'sha256sum', 'shasum', 'md5sum',
  'cd', 'pwd', 'set', 'export', 'unset', 'where', 'which', 'man', 'help',
  'touch', 'mkdir', 'rm', 'cp', 'mv', 'chmod', 'chown',
]);
const SUBSHELL_BINS = new Set(['sh', 'bash', 'zsh', 'dash', 'ksh', 'fish', 'cmd', 'powershell', 'pwsh']);
const HEREDOC_EXEC_BINS = new Set([...SUBSHELL_BINS, 'ssh']);
const START_PROCESS_BINS = new Set(['start-process', 'saps', 'start']);
const START_PROCESS_VALUE_FLAGS = new Set([
  '-workingdirectory', '-verb', '-windowstyle', '-credential',
  '-redirectstandardoutput', '-redirectstandarderror', '-redirectstandardinput',
]);
const RUNNER_VALUE_FLAGS = new Set([
  '-p', '--python', '-w', '--with', '--with-requirements', '-C', '--directory', '--project',
  '--env-file', '--group', '--extra', '--from', '--package', '-n', '--name', '--prefix',
]);
const SHELL_KEYWORDS = new Set(['{', '}', '!', 'if', 'then', 'else', 'elif', 'while', 'until', 'do', 'coproc', 'builtin']);
const CMD_START_VALUE_FLAGS = new Set(['/d', '/affinity', '/node']);
const ENV_ASSIGN_RE = /^[A-Za-z_][A-Za-z0-9_]*=/;
const MAX_SUBSHELL_EXPANSIONS = 1024;
const MAX_EXPANDED_CHARS = 512 * 1024;

const stripExe = (tok) => String(tok || '').replace(/^["']|["']$/g, '').split(/[\\/]/).pop().toLowerCase().replace(/\.(?:exe|cmd|bat|com|mjs|js)$/i, '');
const rawBase = (tok) => String(tok || '').replace(/^["']|["']$/g, '').split(/[\\/]/).pop();

function isExecHeredocTokens(tokens) {
  const unwrapped = unwrapPrefixTokens(tokens);
  return unwrapped.length > 0 && HEREDOC_EXEC_BINS.has(stripExe(unwrapped[0]));
}

function extractShellCommands(input, depth = 0) {
  if (!input || depth > 4) return [];
  const commands = [];
  const nested = [];
  const pendingHeredocs = [];
  let curTokens = [];
  let curRawTokens = [];
  let tok = '';
  let tokHasBackslash = false;
  let tokStart = -1;
  let quote = null;
  let inTok = false;
  let arithDepth = 0;
  let nextPipedFrom = null;
  const lastQuoteIdx = input.lastIndexOf('"');

  const ensureTok = (pos) => { if (!inTok) { inTok = true; tokStart = pos; } };
  const pushTok = (endPos) => {
    if (inTok) {
      curTokens.push(tok);
      curRawTokens.push(input.slice(tokStart, endPos));
      tok = '';
      tokHasBackslash = false;
      tokStart = -1;
      inTok = false;
    }
  };
  const pushCmd = (endPos, isPipe = false) => {
    pushTok(endPos);
    if (curTokens.length) {
      const entry = { tokens: curTokens, rawTokens: curRawTokens, pipedFrom: nextPipedFrom };
      commands.push(entry);
      curTokens = [];
      curRawTokens = [];
      nextPipedFrom = isPipe ? entry : null;
    } else if (!isPipe) {
      nextPipedFrom = null;
    }
  };

  const scanSub = (startIdx, endChar) => {
    let j = startIdx;
    let parens = 1;
    let q = null;
    while (j < input.length) {
      const c = input[j];
      if (q) {
        if (c === '\\' && q === '"' && j + 1 < input.length) { j += 2; continue; }
        if (c === q) q = null;
        j++;
        continue;
      }
      if (c === '\'' || c === '"') { q = c; j++; continue; }
      if (endChar === '`') {
        if (c === '`') return { body: input.slice(startIdx, j), next: j + 1 };
      } else {
        if (c === '(') parens++;
        else if (c === ')') { parens--; if (parens === 0) return { body: input.slice(startIdx, j), next: j + 1 }; }
      }
      j++;
    }
    return { body: input.slice(startIdx), next: input.length };
  };

  const skipHeredocBodies = (idx) => {
    let lastTokens = null;
    let lastExec = false;
    while (pendingHeredocs.length && idx < input.length) {
      const { delim, stripTabs, cmdTokens } = pendingHeredocs.shift();
      let exec;
      if (cmdTokens === lastTokens) {
        exec = lastExec;
      } else {
        lastTokens = cmdTokens;
        exec = isExecHeredocTokens(cmdTokens);
        lastExec = exec;
      }
      const bodyLines = exec ? [] : null;
      while (idx < input.length) {
        const nl = input.indexOf('\n', idx);
        const end = nl === -1 ? input.length : nl;
        let line = input.slice(idx, end).replace(/\r$/, '');
        if (stripTabs) line = line.replace(/^\t+/, '');
        idx = nl === -1 ? input.length : nl + 1;
        if (line === delim) break;
        if (bodyLines) bodyLines.push(line);
      }
      if (bodyLines?.length) nested.push(bodyLines.join('\n'));
    }
    return idx;
  };

  for (let i = 0; i < input.length; i++) {
    const ch = input[i];
    const next = input[i + 1];

    if (quote === '\'') {
      if (ch === '\'') quote = null;
      else { tok += ch; inTok = true; }
      continue;
    }
    if (quote === '"') {
      if (ch === '"') { quote = null; continue; }
      if (ch === '\\' && next === '"') {
        const after = input[i + 2];
        const isPathHint = tokHasBackslash || (tok.length === 2 && /^[A-Za-z]:$/.test(tok)) || tok === '.' || tok === '..';
        const isCmdBoundary = after === undefined || /[;|&)\r\n]/.test(after);
        const isWsBoundary = after === undefined || /[\s;|&)\r\n]/.test(after);
        const hasClosingQuoteAhead = lastQuoteIdx >= i + 2;
        // Handle Windows/PowerShell trailing-backslash directory paths like `"C:\models\";` or `"models\";`
        if ((isPathHint && isWsBoundary) || isCmdBoundary || (isWsBoundary && !hasClosingQuoteAhead)) {
          tok += '\\'; tokHasBackslash = true; inTok = true; quote = null; i++; continue;
        }
        tok += '"'; inTok = true; i++; continue;
      }
      if (ch === '\\' && (next === '\\' || next === '$' || next === '`')) {
        tok += next; if (next === '\\') tokHasBackslash = true; inTok = true; i++; continue;
      }
      if (ch === '$' && next === '(') {
        const sub = scanSub(i + 2, ')');
        nested.push(sub.body);
        i = sub.next - 1;
        inTok = true;
        continue;
      }
      if (ch === '`') {
        const sub = scanSub(i + 1, '`');
        nested.push(sub.body);
        i = sub.next - 1;
        inTok = true;
        continue;
      }
      tok += ch; if (ch === '\\') tokHasBackslash = true; inTok = true;
      continue;
    }

    // Outside quotes: shell comment `# ...` to end of line
    if (ch === '#' && !inTok) {
      const nl = input.indexOf('\n', i);
      if (nl === -1) break;
      pushCmd(i);
      i = pendingHeredocs.length ? skipHeredocBodies(nl + 1) - 1 : nl;
      continue;
    }
    // Outside quotes: line continuation `\<newline>` keeps the same command
    if (ch === '\\' && (next === '\n' || (next === '\r' && input[i + 2] === '\n'))) {
      pushTok(i);
      i += next === '\r' ? 2 : 1;
      continue;
    }
    // Outside quotes: escaped quote `\"` or `\'` is literal, never opens a quoted region
    if (ch === '\\' && (next === '"' || next === '\'')) {
      ensureTok(i);
      tok += next; i++; continue;
    }
    if (ch === '\'' || ch === '"') { ensureTok(i); quote = ch; continue; }
    if (ch === '$' && next === '(') {
      ensureTok(i);
      const sub = scanSub(i + 2, ')');
      nested.push(sub.body);
      i = sub.next - 1;
      continue;
    }
    if (ch === '`') {
      if ((next === '\n' || (next === '\r' && input[i + 2] === '\n')) && input.indexOf('`', i + 1) === -1) {
        pushTok(i);
        i += next === '\r' ? 2 : 1;
        continue;
      }
      ensureTok(i);
      const sub = scanSub(i + 1, '`');
      nested.push(sub.body);
      i = sub.next - 1;
      continue;
    }
    // Arithmetic command `(( ... ))`: prevent bitshift `<<` inside arithmetic from looking like a heredoc
    if (ch === '(' && next === '(') {
      pushCmd(i);
      arithDepth++;
      i++;
      continue;
    }
    if (ch === ')' && next === ')' && arithDepth > 0) {
      pushCmd(i);
      arithDepth--;
      i++;
      continue;
    }
    // Heredoc operator `<<EOF`, `<<-EOF`, `<<'EOF'` (not `<<<` here-string, and not `<<` inside `(( ... ))`)
    if (arithDepth === 0 && ch === '<' && next === '<' && input[i + 2] !== '<') {
      pushTok(i);
      let j = i + 2;
      const stripTabs = input[j] === '-';
      if (stripTabs) j++;
      while (j < input.length && (input[j] === ' ' || input[j] === '\t')) j++;
      let delim = '';
      let dq = null;
      while (j < input.length) {
        const c = input[j];
        if (dq) { if (c === dq) { dq = null; j++; continue; } delim += c; j++; continue; }
        if (c === '\'' || c === '"') { dq = c; j++; continue; }
        if (/[\s;|&()\r\n]/.test(c)) break;
        delim += c; j++;
      }
      if (delim) pendingHeredocs.push({ delim, stripTabs, cmdTokens: curTokens });
      i = j - 1;
      continue;
    }
    if (ch === '\n' || ch === '\r') {
      pushCmd(i);
      if (ch === '\r' && next === '\n') i++;
      if (pendingHeredocs.length) i = skipHeredocBodies(i + 1) - 1;
      continue;
    }
    if (ch === ';' || ch === '(' || ch === ')') { pushCmd(i); continue; }
    if ((ch === '&' && next === '&') || (ch === '|' && next === '|')) { pushCmd(i); i++; continue; }
    if (ch === '|') { pushCmd(i, true); continue; }
    if (ch === '&') {
      const prev = i > 0 ? input[i - 1] : '';
      if (prev === '>' || prev === '<') { ensureTok(i); tok += ch; continue; }
      pushCmd(i);
      continue;
    }
    if (/\s/.test(ch)) { pushTok(i); continue; }
    ensureTok(i);
    tok += ch;
    if (ch === '\\') tokHasBackslash = true;
  }
  pushCmd(input.length);

  for (const body of nested) {
    commands.push(...extractShellCommands(body, depth + 1));
  }
  return commands;
}

function skipRunnerOptions(tokens, startIdx) {
  let i = startIdx;
  while (i < tokens.length) {
    if (tokens[i] === '--') return i + 1;
    if (!tokens[i].startsWith('-')) return i;
    const low = tokens[i].toLowerCase();
    if (!low.includes('=') && RUNNER_VALUE_FLAGS.has(low) && i + 1 < tokens.length) i += 2;
    else i++;
  }
  return i;
}

function skipWrapperFlags(tokens, startIdx, valueFlags = new Set(), { positionalToSkip = 0 } = {}) {
  let i = startIdx;
  while (i < tokens.length) {
    if (tokens[i] === '--') { i++; break; }
    if (!tokens[i].startsWith('-')) break;
    const f = tokens[i];
    if (!f.includes('=') && valueFlags.has(f) && i + 1 < tokens.length) i += 2;
    else i++;
  }
  return Math.min(tokens.length, i + positionalToSkip);
}

function unwrapPrefixCount(tokens) {
  let i = 0;
  while (i < tokens.length) {
    if (SHELL_KEYWORDS.has(tokens[i]) || ENV_ASSIGN_RE.test(tokens[i])) { i++; continue; }
    const b = stripExe(tokens[i]);
    if (b === 'env') {
      i++;
      while (i < tokens.length && (tokens[i].startsWith('-') || ENV_ASSIGN_RE.test(tokens[i]))) i++;
      continue;
    }
    if (b === 'command') {
      i++;
      while (i < tokens.length && tokens[i].startsWith('-')) {
        if (/^-[a-z]*[vV]/.test(tokens[i])) return tokens.length; // `command -v` is lookup only
        i++;
      }
      continue;
    }
    if (b === 'exec') { i = skipWrapperFlags(tokens, i + 1, new Set(['-a'])); continue; }
    if (b === 'nohup') { i++; continue; }
    if (b === 'unbuffer') { i = skipWrapperFlags(tokens, i + 1); continue; }
    if (b === 'caffeinate') { i = skipWrapperFlags(tokens, i + 1, new Set(['-t', '-w'])); continue; }
    if (b === 'time') { i = skipWrapperFlags(tokens, i + 1, new Set(['-f', '-o', '--format', '--output'])); continue; }
    if (b === 'setsid') { i = skipWrapperFlags(tokens, i + 1); continue; }
    if (b === 'nice') { i = skipWrapperFlags(tokens, i + 1, new Set(['-n', '--adjustment'])); continue; }
    if (b === 'sudo' || b === 'doas') { i = skipWrapperFlags(tokens, i + 1, new Set(['-u', '-g', '-C', '-h', '-p', '-r', '-t', '--user', '--group'])); continue; }
    if (b === 'stdbuf') { i = skipWrapperFlags(tokens, i + 1, new Set(['-i', '-o', '-e', '--input', '--output', '--error'])); continue; }
    if (b === 'ionice') { i = skipWrapperFlags(tokens, i + 1, new Set(['-c', '-n', '-p', '--class', '--classdata'])); continue; }
    if (b === 'numactl') {
      i = skipWrapperFlags(tokens, i + 1, new Set(['-N', '-C', '-m', '-p', '-i', '--cpunodebind', '--physcpubind', '--membind', '--preferred', '--interleave']));
      continue;
    }
    if (b === 'taskset') {
      let j = i + 1;
      let hadListFlag = false;
      while (j < tokens.length && tokens[j].startsWith('-')) {
        if ((tokens[j] === '-c' || tokens[j] === '--cpu-list') && j + 1 < tokens.length) { hadListFlag = true; j += 2; }
        else if (tokens[j] === '-p' || tokens[j] === '--pid') return tokens.length;
        else j++;
      }
      i = hadListFlag ? j : Math.min(tokens.length, j + 1); // skip hex mask when -c wasn't used
      continue;
    }
    if (b === 'chrt') {
      let j = i + 1;
      while (j < tokens.length && tokens[j].startsWith('-')) {
        if (tokens[j] === '-p' || tokens[j] === '--pid') return tokens.length;
        j++;
      }
      i = Math.min(tokens.length, j + 1); // skip priority number
      continue;
    }
    if (b === 'timeout') { i = skipWrapperFlags(tokens, i + 1, new Set(['-k', '-s', '--kill-after', '--signal']), { positionalToSkip: 1 }); continue; }
    if (b === 'xargs') { i = skipWrapperFlags(tokens, i + 1, new Set(['-I', '-L', '-n', '-P', '-d', '-E', '-s', '-a', '-J', '--replace', '--max-args', '--max-procs', '--delimiter'])); continue; }
    if (b === 'parallel') {
      i = skipWrapperFlags(tokens, i + 1, new Set([
        '-j', '--jobs', '-P', '--max-procs', '-a', '--arg-file', '-S', '--sshlogin', '--sshloginfile',
        '-I', '-d', '--delimiter', '-n', '--max-args', '-N', '--max-replace-args', '--colsep',
        '--tagstring', '--results', '--joblog', '--wd', '--workdir', '--tmpdir', '--delay',
        '--timeout', '--retries', '--memfree',
      ]));
      continue;
    }
    if (b === 'strace' || b === 'ltrace') {
      let j = i + 1;
      const vflags = new Set(['-e', '-o', '-s', '-S', '-u', '-E', '-P', '-a', '-b', '-I', '-O', '-X', '--trace', '--output', '--string-limit', '--user', '--env']);
      while (j < tokens.length) {
        if (tokens[j] === '--') { j++; break; }
        if (!tokens[j].startsWith('-')) break;
        if (tokens[j] === '-p' || tokens[j] === '--attach' || tokens[j].startsWith('--attach=')) return tokens.length;
        if (!tokens[j].includes('=') && vflags.has(tokens[j]) && j + 1 < tokens.length) j += 2;
        else j++;
      }
      i = j;
      continue;
    }
    if (b === 'systemd-run') {
      i = skipWrapperFlags(tokens, i + 1, new Set([
        '-u', '--unit', '-p', '--property', '-E', '--setenv', '-d', '--description',
        '--slice', '--working-directory', '--uid', '--gid', '-M', '--machine', '-H', '--host',
        '--on-active', '--on-boot', '--on-calendar', '--timer-property',
      ]));
      continue;
    }
    if (b === 'screen') {
      let j = i + 1;
      while (j < tokens.length && tokens[j].startsWith('-')) {
        const f = tokens[j];
        if (f === '--') { j++; break; }
        if (/^-(?:ls|list|wipe|[rRx])$/.test(f)) return tokens.length;
        if (/^-[A-Za-z]*[SchtseT]$/.test(f) && j + 1 < tokens.length) j += 2;
        else j++;
      }
      i = j;
      continue;
    }
    if (b === 'wsl') {
      let j = i + 1;
      while (j < tokens.length && tokens[j].startsWith('-')) {
        const low = tokens[j].toLowerCase();
        if (low === '-e' || low === '--exec' || low === '--') { j++; break; }
        if ((low === '-d' || low === '--distribution' || low === '-u' || low === '--user' || low === '--cd' || low === '--shell-type') && j + 1 < tokens.length) j += 2;
        else j++;
      }
      i = j;
      continue;
    }
    // Check `gpu-guard run` before unwrapping `npx`/`pnpx`/`bunx`
    if (isGpuGuardRunWrapper(tokens, i)) break;
    if (b === 'npx' || b === 'pnpx' || b === 'bunx') {
      i = skipRunnerOptions(tokens, i + 1);
      continue;
    }
    const sub = String(tokens[i + 1] || '').toLowerCase();
    if ((b === 'docker' || b === 'podman' || b === 'nerdctl') && sub === 'exec') {
      i = skipWrapperFlags(tokens, i + 2, new Set(['-e', '--env', '--env-file', '-u', '--user', '-w', '--workdir', '--detach-keys']), { positionalToSkip: 1 });
      continue;
    }
    if ((b === 'uv' || b === 'poetry' || b === 'pipenv' || b === 'pdm' || b === 'conda' || b === 'pipx') && sub === 'run') {
      i = skipRunnerOptions(tokens, i + 2);
      continue;
    }
    if (b === 'npm' && sub === 'exec') {
      i = skipRunnerOptions(tokens, i + 2);
      continue;
    }
    if ((b === 'pnpm' || b === 'yarn') && (sub === 'exec' || sub === 'dlx')) {
      i = skipRunnerOptions(tokens, i + 2);
      continue;
    }
    break;
  }
  return i;
}

function unwrapPrefixTokens(tokens) {
  return tokens.slice(unwrapPrefixCount(tokens));
}

function isGpuGuardRunWrapper(tokens, start = 0) {
  if (start >= tokens.length) return false;
  const b0 = stripExe(tokens[start]);
  if (b0 === 'gpu-guard') return tokens[start + 1] === 'run';
  if (b0 === 'node') {
    let i = start + 1;
    while (i < tokens.length && tokens[i].startsWith('-')) {
      if (tokens[i] === '-e' || tokens[i] === '--eval' || tokens[i] === '-p' || tokens[i] === '--print') return false;
      i++;
    }
    if (i < tokens.length && stripExe(tokens[i]) === 'gpu-guard') return tokens[i + 1] === 'run';
    return false;
  }
  if (b0 === 'npx' || b0 === 'pnpx' || b0 === 'bunx') {
    let i = start + 1;
    while (i < tokens.length && tokens[i].startsWith('-')) i++;
    const pkg = String(tokens[i] || '').toLowerCase();
    if (pkg === 'gpu-guard' || pkg === '@malsa-dev/gpu-guard' || pkg.startsWith('@malsa-dev/gpu-guard@')) {
      return tokens[i + 1] === 'run';
    }
  }
  return false;
}

function extractSubshellBody(tokens) {
  const b0 = stripExe(tokens[0]);
  if (b0 === 'eval' && tokens.length > 1) {
    let k = 1;
    while (k < tokens.length && stripExe(tokens[k]) === 'eval') k++;
    return k < tokens.length ? tokens.slice(k).join(' ') : null;
  }
  if (b0 === 'watch' && tokens.length > 1) {
    const start = skipWrapperFlags(tokens, 1, new Set(['-n', '--interval', '-d', '--differences']));
    return start < tokens.length ? tokens.slice(start).join(' ') : null;
  }
  if (b0 === 'script' && tokens.length > 1) {
    for (let i = 1; i < tokens.length; i++) {
      const f = tokens[i];
      if (f === '--') break;
      if ((f === '-c' || f === '--command') && i + 1 < tokens.length) return tokens[i + 1];
      if (f.startsWith('--command=')) return f.slice('--command='.length);
    }
    return null;
  }
  if (b0 === 'tmux' && tokens.length > 2) {
    const sub = String(tokens[1] || '').toLowerCase();
    if (sub === 'new' || sub === 'new-session' || sub === 'neww' || sub === 'new-window' || sub === 'splitw' || sub === 'split-window' || sub === 'respawnp' || sub === 'respawn-pane') {
      const start = skipWrapperFlags(tokens, 2, new Set(['-s', '-n', '-c', '-t', '-e', '-f', '-x', '-y', '-F', '-l', '-p']));
      return start < tokens.length ? tokens.slice(start).join(' ') : null;
    }
    return null;
  }
  if (!SUBSHELL_BINS.has(b0)) return null;
  for (let i = 1; i < tokens.length - 1; i++) {
    const f = tokens[i].toLowerCase();
    if (b0 === 'cmd' && (f === '/c' || f === '/k')) return tokens.slice(i + 1).join(' ');
    if ((b0 === 'powershell' || b0 === 'pwsh') && (f === '-c' || f === '-command')) return tokens.slice(i + 1).join(' ');
    if (b0 !== 'cmd' && b0 !== 'powershell' && b0 !== 'pwsh' && /^-[a-z]*c$/.test(f)) return tokens[i + 1];
  }
  return null;
}

function extractFindExecCommands(tokens) {
  const out = [];
  for (let i = 1; i < tokens.length; i++) {
    const f = tokens[i].toLowerCase();
    if (f !== '-exec' && f !== '-execdir' && f !== '-ok' && f !== '-okdir') continue;
    const sub = [];
    for (i = i + 1; i < tokens.length; i++) {
      if (tokens[i] === ';' || tokens[i] === '\\;' || tokens[i] === '+') break;
      sub.push(tokens[i]);
    }
    if (sub.length) out.push(sub);
  }
  return out;
}

function extractStartProcessCommand(tokens, nextTokens = null) {
  if (!tokens.length || !START_PROCESS_BINS.has(stripExe(tokens[0]))) return null;
  let startIdx = 0;
  let consumedNext = false;
  while (startIdx < tokens.length && START_PROCESS_BINS.has(stripExe(tokens[startIdx]))) {
    const b0 = stripExe(tokens[startIdx]);
    let exe = null;
    let exeIdx = -1;
    const args = [];
    let hasExplicitArgs = false;
    for (let i = startIdx + 1; i < tokens.length; i++) {
      const low = tokens[i].toLowerCase();
      if (b0 === 'start' && low.startsWith('/')) {
        if (CMD_START_VALUE_FLAGS.has(low) && i + 1 < tokens.length) i++;
        continue;
      }
      if (low === '-filepath' && i + 1 < tokens.length) { exe = tokens[++i]; exeIdx = i; hasExplicitArgs = true; continue; }
      if ((low === '-argumentlist' || low === '-args') && i + 1 < tokens.length) {
        hasExplicitArgs = true;
        for (let j = i + 1; j < tokens.length; j++) {
          if (tokens[j].startsWith('-')) { i = j - 1; break; }
          if (tokens[j] === '@' && nextTokens && j === tokens.length - 1) {
            for (const nt of nextTokens) args.push(...String(nt).split(/[\s,]+/).filter(Boolean));
            consumedNext = true;
            i = j;
            break;
          }
          args.push(...String(tokens[j]).replace(/^@/, '').split(/[\s,]+/).filter(Boolean));
          i = j;
        }
        continue;
      }
      if (START_PROCESS_VALUE_FLAGS.has(low) && i + 1 < tokens.length) { i++; continue; }
      if (tokens[i].startsWith('-')) continue;
      if (!exe) {
        if (b0 === 'start' && tokens[i] === '' && i + 1 < tokens.length) continue; // skip empty cmd window title ""
        exe = tokens[i];
        exeIdx = i;
        if (!hasExplicitArgs && START_PROCESS_BINS.has(stripExe(exe))) break;
      } else args.push(...String(tokens[i]).split(/[\s,]+/).filter(Boolean));
    }
    if (!exe) return null;
    if (!hasExplicitArgs && START_PROCESS_BINS.has(stripExe(exe)) && exeIdx > startIdx) {
      startIdx = exeIdx;
      continue;
    }
    return { command: [exe, ...args], consumedNext };
  }
  return null;
}

function isPythonPipCommand(bin, tokens) {
  if (bin !== 'python' && bin !== 'python3' && bin !== 'py' && !/^python3?\.\d+$/.test(bin)) return false;
  for (let i = 1; i < tokens.length - 1; i++) {
    if (tokens[i] === '-m') return String(tokens[i + 1] || '').toLowerCase() === 'pip';
    if (!tokens[i].startsWith('-')) return false;
  }
  return false;
}

function isStdinShell(tokens) {
  const b0 = stripExe(tokens[0]);
  if (!SUBSHELL_BINS.has(b0)) return false;
  for (let i = 1; i < tokens.length; i++) {
    const t = tokens[i];
    if (t === '-' || t === '--' || t.startsWith('-')) continue;
    return false;
  }
  return true;
}

function extractPipedText(prevEntry) {
  if (!prevEntry) return null;
  const prev = unwrapPrefixTokens(prevEntry.tokens);
  if (!prev.length) return null;
  const b0 = stripExe(prev[0]);
  if (b0 !== 'echo' && b0 !== 'printf' && b0 !== 'write-output') return null;
  let i = 1;
  if (b0 === 'echo') {
    while (i < prev.length && /^-[neE]+$/.test(prev[i])) i++;
    return prev.slice(i).join(' ').replace(/\\n/g, '\n');
  }
  if (b0 === 'printf') {
    const args = prev.slice(1);
    if (!args.length) return null;
    if (args.length > 1 && args[0].includes('%')) {
      return args.slice(1).join('\n').replace(/\\n/g, '\n');
    }
    return args.join(' ').replace(/\\n/g, '\n');
  }
  return prev.slice(1).join(' ');
}

function formatSuggestionSegment(tokens, rawTokens) {
  if (rawTokens && rawTokens.length === tokens.length) return rawTokens.join(' ');
  return tokens.map((t) => (/\s/.test(t) ? JSON.stringify(t) : t)).join(' ');
}

export function findHookMatch(cmd, config) {
  const trimmed = String(cmd || '').trim();
  if (!trimmed) return null;
  const patterns = (config.hookCommands || []).map((p) => { try { return new RegExp(p, 'i'); } catch { return null; } }).filter(Boolean);
  if (!patterns.length) return null;

  const queue = extractShellCommands(trimmed);
  let expansions = 0;
  let expandedChars = 0;
  for (let idx = 0; idx < queue.length; idx++) {
    const entry = queue[idx];
    const skip = unwrapPrefixCount(entry.tokens);
    const tokens = entry.tokens.slice(skip);
    const rawTokens = entry.rawTokens ? entry.rawTokens.slice(skip) : null;
    if (!tokens.length) continue;
    if (isGpuGuardRunWrapper(tokens)) continue;

    const subBody = extractSubshellBody(tokens);
    if (subBody) {
      if (expansions < MAX_SUBSHELL_EXPANSIONS && expandedChars + subBody.length <= MAX_EXPANDED_CHARS) {
        expandedChars += subBody.length;
        const subCmds = extractShellCommands(subBody, 1);
        expansions += subCmds.length;
        queue.push(...subCmds);
      }
      continue;
    }

    if (entry.pipedFrom && isStdinShell(tokens)) {
      const piped = extractPipedText(entry.pipedFrom);
      if (piped && expansions < MAX_SUBSHELL_EXPANSIONS && expandedChars + piped.length <= MAX_EXPANDED_CHARS) {
        expandedChars += piped.length;
        const subCmds = extractShellCommands(piped, 1);
        expansions += subCmds.length;
        queue.push(...subCmds);
      }
      continue;
    }

    const nextEntry = queue[idx + 1] || null;
    const startProc = extractStartProcessCommand(tokens, nextEntry ? nextEntry.tokens : null);
    if (startProc) {
      if (startProc.consumedNext) idx++;
      if (expansions < MAX_SUBSHELL_EXPANSIONS) {
        expansions++;
        queue.push({ tokens: startProc.command, rawTokens: null, pipedFrom: null });
      }
      continue;
    }

    const bin = stripExe(tokens[0]);
    if (bin === 'find') {
      if (expansions < MAX_SUBSHELL_EXPANSIONS) {
        const execCmds = extractFindExecCommands(tokens);
        expansions += execCmds.length;
        for (const sub of execCmds) queue.push({ tokens: sub, rawTokens: null, pipedFrom: null });
      }
      continue;
    }
    if (NON_GPU_BINS.has(bin)) continue;
    if (bin === 'uv' && String(tokens[1] || '').toLowerCase() === 'pip') continue;
    if (isPythonPipCommand(bin, tokens)) continue;

    const normalized = [rawBase(tokens[0]), ...tokens.slice(1)].join(' ');
    if (patterns.some((re) => re.test(normalized))) {
      return formatSuggestionSegment(tokens, rawTokens);
    }
  }
  return null;
}

export function matchesHookCommand(cmd, config) {
  return findHookMatch(cmd, config) !== null;
}

function normalizeProcEntry(val) {
  if (typeof val === 'number') {
    return Number.isInteger(val) && val >= 0 ? { ppid: val, start: null, startMs: null, coarse: false } : null;
  }
  if (val && typeof val === 'object') {
    const ppid = Number(val.ppid);
    if (!Number.isInteger(ppid) || ppid < 0) return null;
    let start = null;
    if (typeof val.start === 'bigint') start = val.start;
    else if (typeof val.start === 'number' && Number.isFinite(val.start)) start = BigInt(Math.trunc(val.start));
    else if (typeof val.start === 'string' && /^-?\d+$/.test(val.start)) start = BigInt(val.start);
    const startMs = typeof val.startMs === 'number' && Number.isFinite(val.startMs) ? val.startMs : null;
    return { ppid, start, startMs, coarse: Boolean(val.coarse) };
  }
  return null;
}

function toProcessTable(parentByPid, processes = []) {
  const map = new Map();
  if (parentByPid instanceof Map) {
    for (const [k, v] of parentByPid.entries()) {
      const pid = Number(k);
      const entry = normalizeProcEntry(v);
      if (Number.isInteger(pid) && pid > 0 && entry) map.set(pid, entry);
    }
  } else if (parentByPid && typeof parentByPid === 'object') {
    for (const [k, v] of Object.entries(parentByPid)) {
      const pid = Number(k);
      const entry = normalizeProcEntry(v);
      if (Number.isInteger(pid) && pid > 0 && entry) map.set(pid, entry);
    }
  }
  for (const p of processes || []) {
    if (Number.isInteger(p.pid) && p.pid > 0 && Number.isInteger(p.ppid) && p.ppid >= 0 && !map.has(p.pid)) {
      const entry = normalizeProcEntry(p);
      if (entry) map.set(p.pid, entry);
    }
  }
  return map;
}

export function collectDescendantPids(roots, parentByPid, processes = [], opts = {}) {
  const table = toProcessTable(parentByPid, processes);
  let hasTimestamps = Boolean(opts.requireTimestamps);
  if (!hasTimestamps) {
    for (const e of table.values()) {
      if (e.start !== null) { hasTimestamps = true; break; }
    }
  }
  const childrenByPid = new Map();
  for (const [pid, info] of table.entries()) {
    if (hasTimestamps) {
      const parentInfo = table.get(info.ppid);
      // Fail closed for attribution (fail-safe for reservation) on missing or inverted timestamps:
      // blocks Windows orphan PID-reuse trees where an older orphan points at a recycled parent PID.
      if (!parentInfo || parentInfo.start === null || info.start === null) continue;
      const tolerance = info.coarse ? 1n : 0n;
      if (info.start + tolerance < parentInfo.start) continue;
    }
    if (!childrenByPid.has(info.ppid)) childrenByPid.set(info.ppid, []);
    childrenByPid.get(info.ppid).push(pid);
  }
  const visited = new Set();
  const queue = [];
  for (const r of roots) {
    if (Number.isInteger(r) && r > 0 && !visited.has(r)) {
      visited.add(r);
      queue.push(r);
    }
  }
  for (let i = 0; i < queue.length && visited.size < 4096; i++) {
    const kids = childrenByPid.get(queue[i]);
    if (!kids) continue;
    for (const k of kids) {
      if (!visited.has(k)) {
        visited.add(k);
        queue.push(k);
      }
    }
  }
  return visited;
}

const isTimestampedLease = (lease) => (
  (typeof lease.createdAt === 'number' && Number.isFinite(lease.createdAt))
  || Boolean(lease.since)
  || lease.pidStart != null
  || lease.childPidStart != null
);

function validLeaseRoots(lease, table, { hasTimestamps = false, probeFailed = false, strictVerification = false } = {}) {
  if (probeFailed) return [];
  const out = [];
  const createdMs = typeof lease.createdAt === 'number' && Number.isFinite(lease.createdAt)
    ? lease.createdAt
    : (lease.since ? Date.parse(lease.since) : NaN);
  const childRefMs = typeof lease.childAttachedAt === 'number' && Number.isFinite(lease.childAttachedAt)
    ? lease.childAttachedAt
    : createdMs;
  const leaseHasTimestamp = isTimestampedLease(lease);
  const mustVerify = hasTimestamps || (strictVerification && leaseHasTimestamp && table.size === 0);
  const check = (pid, refMs, startToken) => {
    if (!Number.isInteger(pid) || pid <= 0) return;
    const entry = table.get(pid);
    if (!entry) {
      if (mustVerify) return;
      out.push(pid);
      return;
    }
    if (hasTimestamps && entry.start === null) return;
    if (startToken != null && entry.start !== null && String(entry.start) !== String(startToken)) return;
    if (Number.isFinite(refMs) && entry.startMs !== null && entry.startMs > refMs + 1000) return;
    out.push(pid);
  };
  check(lease.pid, createdMs, lease.pidStart);
  check(lease.childPid, childRefMs, lease.childPidStart);
  return out;
}

export function evaluateGate({
  config,
  snapshot,
  leases = [],
  adapters = { comfyui: [], ollama: null },
  request = {},
  ancestorLeaseIds = new Set(),
  selfPids = new Set(),
  parentByPid = null,
  now = Date.now(),
}) {
  const mode = request.mode || config.mode;
  if (!MODES.has(mode)) throw new Error(`Invalid mode "${mode}" (use exclusive, threshold, budget)`);
  const engageUsedAtBytes = request.engageUsedAtBytes !== undefined ? request.engageUsedAtBytes : config.engageUsedAtBytes;
  const minFreeBytes = request.minFreeBytes !== undefined ? request.minFreeBytes : config.minFreeBytes;
  const minFreeRamBytes = request.minFreeRamBytes !== undefined ? request.minFreeRamBytes : config.minFreeRamBytes;
  const requestNeedBytes = request.needBytes !== undefined ? request.needBytes : config.defaultNeedBytes;

  const targetGpu = snapshot.gpuIndex ?? config.gpuIndex ?? 0;
  const scopedLeases = snapshot.pool === 'unified'
    ? leases
    : leases.filter((l) => (l.gpuIndex ?? 0) === targetGpu);
  const otherLeases = scopedLeases.filter((l) => !ancestorLeaseIds.has(l.id));
  const reentrant = scopedLeases.some((l) => ancestorLeaseIds.has(l.id));
  const reasons = [];
  const info = [];
  let impossible = false;

  const { totalBytes = 0, usedBytes: measuredUsedBytes = 0, freeBytes: measuredFreeBytes = 0 } = snapshot.memory;

  // Unified fail-safe 2-tier reservation model:
  // Tier 1 (Per-process tree attribution): when snapshot.processes reports VRAM for a lease's
  //   wrapper pid, childPid, or any descendant worker (via parentByPid / ppid), compute exact
  //   pending = max(0, need - actualVram) directly without interference from other processes.
  //   Never use external process sums as an aggregate floor (Windows PDH process sums can exceed
  //   adapter usage, and external daemons like Ollama hold VRAM outside the client PID tree).
  // Tier 2 (Pessimistic aggregate fallback): for leases without per-process VRAM attribution
  //   (cold-starting at 0 B, UMA/sysfs backends, or daemon-held VRAM), pure --need sets track
  //   `pending = min(sumNeed, max(0, maxBaseline + sumNeed - unmeasuredUsed))` with zero
  //   double-counting once weights load, while any concurrent unbudgeted lease, cross-pool mix,
  //   or unverified telemetry fails safe by holding full `--need` until ambiguity clears.
  const procByPid = new Map();
  for (const p of snapshot.processes || []) {
    if (p.pid > 0 && p.vramBytes > 0) procByPid.set(p.pid, (procByPid.get(p.pid) || 0) + p.vramBytes);
  }
  const hasProcessTelemetry = procByPid.size > 0;
  const probeFailed = parentByPid instanceof Map && parentByPid.size === 0;
  const resolvedProcessTable = toProcessTable(parentByPid || snapshot.parentPids, snapshot.processes);
  let hasTableTimestamps = false;
  for (const e of resolvedProcessTable.values()) {
    if (e.start !== null) { hasTableTimestamps = true; break; }
  }
  const rootVerifyOpts = { hasTimestamps: hasTableTimestamps, probeFailed, strictVerification: true };

  const allLeaseTreePids = collectDescendantPids(
    scopedLeases.flatMap((l) => validLeaseRoots(l, resolvedProcessTable, rootVerifyOpts)),
    resolvedProcessTable,
    snapshot.processes,
  );

  const attributedPids = new Set();
  const leaseActualVram = (l) => {
    const tree = collectDescendantPids(validLeaseRoots(l, resolvedProcessTable, rootVerifyOpts), resolvedProcessTable, snapshot.processes);
    let sum = 0;
    for (const pid of tree) {
      if (!attributedPids.has(pid) && procByPid.has(pid)) {
        attributedPids.add(pid);
        sum += procByPid.get(pid);
      }
    }
    return Math.min(sum, measuredUsedBytes);
  };

  const unattributedBudgeted = [];
  const activeUnbudgeted = [];
  let attributedActualSum = 0;
  let attributedPendingSum = 0;

  for (const l of otherLeases) {
    if (!(l.needBytes > 0)) activeUnbudgeted.push(l);
    const actual = leaseActualVram(l);
    if (actual > 0) {
      attributedActualSum += actual;
      if (l.needBytes > 0) {
        attributedPendingSum += Math.max(0, l.needBytes - actual);
      }
    } else if (l.needBytes > 0) {
      unattributedBudgeted.push(l);
    }
  }

  const unmeasuredPoolUsed = Math.max(0, measuredUsedBytes - attributedActualSum);
  let maskedPendingSum = 0;
  let aggPending = 0;

  const samePoolBudgeted = [];
  for (const l of unattributedBudgeted) {
    const unverifiedTelemetry = probeFailed
      || (hasProcessTelemetry && !hasTableTimestamps && resolvedProcessTable.size === 0 && isTimestampedLease(l));
    if ((l.pool && l.pool !== snapshot.pool) || unverifiedTelemetry) maskedPendingSum += l.needBytes;
    else samePoolBudgeted.push(l);
  }

  if (samePoolBudgeted.length > 0) {
    if (activeUnbudgeted.length === 0) {
      const aggNeedSum = samePoolBudgeted.reduce((s, l) => s + l.needBytes, 0);
      const rawMaxBaseline = Math.max(...samePoolBudgeted.map((l) => l.baselineUnmanagedBytes ?? 0));
      aggPending = Math.min(aggNeedSum, Math.max(0, rawMaxBaseline + aggNeedSum - unmeasuredPoolUsed));
    } else {
      // Any active unbudgeted lease can grow or shift arbitrarily while an unattributed
      // budgeted lease unloads/reloads; fail safe by holding full --need until unbudgeted leases exit.
      for (const l of samePoolBudgeted) maskedPendingSum += l.needBytes;
    }
  }

  const pendingReservedBytes = attributedPendingSum + maskedPendingSum + aggPending;
  const effectiveUsedBytes = measuredUsedBytes + pendingReservedBytes;
  const effectiveFreeBytes = totalBytes > 0
    ? Math.max(0, Math.min(measuredFreeBytes, totalBytes - effectiveUsedBytes))
    : measuredFreeBytes;
  const sumActiveNeed = otherLeases.reduce((s, l) => s + (l.needBytes || 0), 0);
  const warmupBlockers = otherLeases.filter((l) => !(l.needBytes > 0) && now < (l.warmupUntil || 0));

  if (!reentrant && requestNeedBytes > 0 && totalBytes > 0 && requestNeedBytes > totalBytes) {
    impossible = true;
    reasons.push({
      kind: 'impossible-need',
      requestNeedBytes,
      totalBytes,
      message: `Requested --need ${formatBytes(requestNeedBytes)} exceeds total device memory (${formatBytes(totalBytes)})`,
    });
  }
  if (!reentrant && minFreeBytes !== null && totalBytes > 0 && minFreeBytes > totalBytes) {
    impossible = true;
    reasons.push({
      kind: 'impossible-threshold',
      minFreeBytes,
      totalBytes,
      message: `Configured --when-free-lt ${formatBytes(minFreeBytes)} exceeds total device memory (${formatBytes(totalBytes)})`,
    });
  }

  const activeExclusive = otherLeases.find((l) => l.exclusive);
  if (activeExclusive) {
    reasons.push({ kind: 'exclusive-lease', name: activeExclusive.name, pid: activeExclusive.pid, since: activeExclusive.since, message: `Exclusive lease held by "${activeExclusive.name}" (pid ${activeExclusive.pid})` });
  } else if (mode === 'exclusive' && otherLeases.length && !reentrant) {
    const f = otherLeases[0];
    reasons.push({ kind: 'lease', name: f.name, pid: f.pid, since: f.since, activeCount: otherLeases.length, message: `${otherLeases.length} active lease(s), including "${f.name}" (pid ${f.pid})` });
  }

  if (!reentrant && warmupBlockers.length) {
    const b = warmupBlockers[0];
    const remainingMs = Math.max(0, b.warmupUntil - now);
    reasons.push({ kind: 'warmup-gate', name: b.name, pid: b.pid, remainingMs, message: `"${b.name}" (pid ${b.pid}) is still warming up (${formatDuration(remainingMs)} left)` });
  }

  // Prevent unbudgeted jobs from entering while unattributed --need reservations are still pending
  // in threshold mode (otherwise an unbudgeted job's memory jump would mask the budgeted job loading).
  if (!reentrant && mode === 'threshold' && !(requestNeedBytes > 0) && (aggPending + maskedPendingSum) > 0) {
    const detail = activeUnbudgeted.length > 0
      ? 'until active unbudgeted lease(s) finish (or pass --need <size> to run now)'
      : 'to finish loading before starting an unbudgeted job (or pass --need <size>)';
    reasons.push({
      kind: 'pending-budget-gate',
      pendingReservedBytes: aggPending + maskedPendingSum,
      message: `Holding ${formatBytes(aggPending + maskedPendingSum)} of --need reservation(s) ${detail}`,
    });
  }

  if (!reentrant) {
    if (engageUsedAtBytes !== null && effectiveUsedBytes >= engageUsedAtBytes) {
      reasons.push({ kind: 'used-threshold', effectiveUsedBytes, thresholdBytes: engageUsedAtBytes, message: `Used ${formatBytes(effectiveUsedBytes)} >= ${formatBytes(engageUsedAtBytes)}` });
    }
    if (minFreeBytes !== null && effectiveFreeBytes < minFreeBytes) {
      reasons.push({ kind: 'min-free', effectiveFreeBytes, minFreeBytes, message: `Free ${formatBytes(effectiveFreeBytes)} < ${formatBytes(minFreeBytes)}` });
    }
    if (requestNeedBytes > 0 && !impossible) {
      const projectedUsed = effectiveUsedBytes + requestNeedBytes;
      const projectedFree = effectiveFreeBytes - requestNeedBytes;
      if (otherLeases.length === 0) {
        if (requestNeedBytes > measuredFreeBytes) {
          reasons.push({ kind: 'insufficient-free', requestNeedBytes, measuredFreeBytes, message: `Need ${formatBytes(requestNeedBytes)} exceeds current free memory (${formatBytes(measuredFreeBytes)})` });
        }
      } else if (mode === 'budget') {
        const headroom = minFreeBytes ?? 0;
        if (projectedFree < headroom) {
          reasons.push({ kind: 'budget-exceeded', requestNeedBytes, effectiveFreeBytes, headroomBytes: headroom, message: `Need ${formatBytes(requestNeedBytes)} exceeds available budget (${formatBytes(effectiveFreeBytes - headroom)} spare)` });
        } else if (engageUsedAtBytes !== null && projectedUsed > engageUsedAtBytes) {
          reasons.push({ kind: 'budget-used-cap', requestNeedBytes, projectedUsedBytes: projectedUsed, thresholdBytes: engageUsedAtBytes, message: `Need ${formatBytes(requestNeedBytes)} would push used memory to ${formatBytes(projectedUsed)} (> ${formatBytes(engageUsedAtBytes)})` });
        }
      } else if (mode === 'threshold') {
        if (minFreeBytes !== null && projectedFree < minFreeBytes) {
          reasons.push({ kind: 'projected-min-free', requestNeedBytes, projectedFreeBytes: projectedFree, minFreeBytes, message: `Starting ${formatBytes(requestNeedBytes)} job would drop free memory to ${formatBytes(projectedFree)} (< ${formatBytes(minFreeBytes)})` });
        } else if (minFreeBytes === null && projectedFree < 0) {
          reasons.push({ kind: 'insufficient-free', requestNeedBytes, effectiveFreeBytes, message: `Need ${formatBytes(requestNeedBytes)} exceeds remaining effective free memory (${formatBytes(effectiveFreeBytes)})` });
        }
        if (engageUsedAtBytes !== null && projectedUsed > engageUsedAtBytes) {
          reasons.push({ kind: 'projected-used-threshold', requestNeedBytes, projectedUsedBytes: projectedUsed, thresholdBytes: engageUsedAtBytes, message: `Starting ${formatBytes(requestNeedBytes)} job would push used memory to ${formatBytes(projectedUsed)} (> ${formatBytes(engageUsedAtBytes)})` });
        }
      }
    } else if (mode === 'budget' && otherLeases.length > 0) {
      reasons.push({ kind: 'budget-need-required', message: 'Budget mode requires --need (or defaultNeedBytes) to run concurrently with active leases' });
    }
  }

  for (const c of adapters.comfyui || []) {
    if (!c.running && !c.pending) continue;
    const item = { kind: 'comfyui-queue', url: c.url, running: c.running, pending: c.pending, message: `ComfyUI at ${c.url} has ${c.running} running, ${c.pending} pending` };
    if (mode === 'exclusive' && config.adapters?.comfyui?.blockOnQueue !== false && !reentrant) reasons.push(item);
    else info.push(item);
  }
  if (adapters.ollama?.reachable && adapters.ollama.models.length) {
    info.push({ kind: 'ollama-loaded', url: adapters.ollama.url, models: adapters.ollama.models.map((m) => m.name), vramBytes: adapters.ollama.totalVramBytes });
  }
  if (mode === 'exclusive' && !reentrant && config.unmanagedVramBytes !== null) {
    const ignored = new Set((config.ignoreProcesses || []).map((s) => s.toLowerCase()));
    for (const p of snapshot.processes || []) {
      if (p.vramBytes <= config.unmanagedVramBytes || selfPids.has(p.pid) || allLeaseTreePids.has(p.pid) || ignored.has((p.name || '').toLowerCase()) || matchesAny(p.cmd, config.ignoreCmdPatterns)) continue;
      reasons.push({ kind: 'unmanaged-vram', pid: p.pid, name: p.name, vramBytes: p.vramBytes, message: `${p.name} (pid ${p.pid}) using ${formatBytes(p.vramBytes)} (> ${formatBytes(config.unmanagedVramBytes)})` });
    }
  }
  if (!reentrant && snapshot.pool !== 'unified' && minFreeRamBytes !== null && snapshot.ram.freeBytes < minFreeRamBytes) {
    reasons.push({ kind: 'ram-floor', freeRamBytes: snapshot.ram.freeBytes, minFreeRamBytes, message: `Free RAM ${formatBytes(snapshot.ram.freeBytes)} < ${formatBytes(minFreeRamBytes)}` });
  }

  return {
    canAcquire: reasons.length === 0,
    busy: reasons.length > 0,
    impossible,
    reentrant,
    mode,
    reasons,
    info,
    baselineForNewLease: Math.max(0, effectiveUsedBytes - sumActiveNeed),
    effective: {
      pool: snapshot.pool, backend: snapshot.backend, gpuName: snapshot.gpuName, gpuIndex: targetGpu,
      totalBytes, measuredUsedBytes, measuredFreeBytes, pendingReservedBytes, effectiveUsedBytes, effectiveFreeBytes,
      ramFreeBytes: snapshot.ram.freeBytes, ramTotalBytes: snapshot.ram.totalBytes, activeLeases: scopedLeases.length,
    },
  };
}

async function sample(config, request, deps) {
  const [snapshot, adapters] = await Promise.all([
    (deps.probeSystem || probeSystem)({ gpuIndex: config.gpuIndex, pool: request.pool || config.pool }, deps.probeDeps),
    (deps.probeAdapters || probeAdapters)(config, deps.adapterDeps),
  ]);
  return { snapshot, adapters };
}

async function maybeProbeParents(snapshot, leases, deps) {
  if (deps.parentByPid) return deps.parentByPid;
  if (snapshot.parentPids) return snapshot.parentPids;
  if (!leases.length || !(snapshot.processes || []).length) return null;
  const aliveCheck = deps.isAlive || isPidAlive;
  const needsTree = snapshot.processes.some((p) => (
    p.vramBytes > 0
    && !Number.isInteger(p.ppid)
    && aliveCheck(p.pid)
  ));
  if (!needsTree) return null;
  return (deps.probeProcessParents || probeProcessParents)(deps.probeDeps);
}

function sanitizeSnapshot(snapshot) {
  const { parentPids: _omit, ...rest } = snapshot;
  return {
    ...rest,
    processes: (snapshot.processes || []).map(({ pid, name, vramBytes }) => ({ pid, name, vramBytes })),
  };
}

export async function inspectStatus({ config, request = {}, env = process.env, deps = {} }) {
  const store = deps.store || new StateStore(defaultStateDir(config, env));
  const { snapshot, adapters } = await sample(config, request, deps);
  const leases = store.listLeases({ readonly: true });
  const queue = store.listQueue({ readonly: true });
  const parentByPid = await maybeProbeParents(snapshot, leases, deps);
  const gate = evaluateGate({
    config, snapshot, leases, adapters, request, parentByPid,
    ancestorLeaseIds: parseAncestorLeases(env),
    selfPids: new Set([process.pid, process.ppid].filter(Boolean)),
    now: deps.now ? deps.now() : Date.now(),
  });
  return { ...gate, leases, queue, snapshot: sanitizeSnapshot(snapshot), adapters, errors: snapshot.errors || [] };
}

function makeError(code, message, status) {
  const err = new Error(message);
  err.code = code;
  err.status = status;
  return err;
}

const impossibleMessage = (reasons) =>
  reasons.find((r) => r.kind === 'impossible-need' || r.kind === 'impossible-threshold')?.message || 'Impossible request';

export async function waitUntilReady({ config, request = {}, timeoutMs = null, onWait = null, env = process.env, deps = {} }) {
  const nowFn = deps.now || (() => Date.now());
  const deadline = timeoutMs === null ? null : nowFn() + timeoutMs;
  const pollMs = Math.max(200, request.pollMs ?? config.pollMs);
  let lastKey = null;
  while (true) {
    const st = await inspectStatus({ config, request, env, deps });
    if (st.canAcquire) return st;
    if (st.impossible) throw makeError('GPU_GUARD_IMPOSSIBLE', impossibleMessage(st.reasons), st);
    const key = st.reasons.map((r) => r.kind).join(',');
    if (key !== lastKey && onWait) { onWait(st); lastKey = key; }
    if (deadline !== null && nowFn() >= deadline) throw makeError('GPU_GUARD_TIMEOUT', `Timed out waiting for GPU: ${key}`, st);
    await sleep(deadline === null ? pollMs : Math.min(pollMs, Math.max(50, deadline - nowFn())));
  }
}

export async function acquireLease({ config, name, pid = process.pid, request = {}, timeoutMs = null, onWait = null, env = process.env, deps = {} }) {
  const store = deps.store || new StateStore(defaultStateDir(config, env));
  const aliveCheck = deps.isAlive || isPidAlive;
  if (!aliveCheck(pid)) throw makeError('GPU_GUARD_USAGE', `Target pid ${pid} is not running`, null);

  const nowFn = deps.now || (() => Date.now());
  const deadline = timeoutMs === null ? null : nowFn() + timeoutMs;
  const pollMs = Math.max(200, request.pollMs ?? config.pollMs);
  const mode = request.mode || config.mode;
  const needBytes = request.needBytes !== undefined ? request.needBytes : config.defaultNeedBytes;
  const warmupMs = request.warmupMs !== undefined ? request.warmupMs : config.warmupMs;
  const ancestorLeaseIds = parseAncestorLeases(env);

  const activeAncestors = store.listLeases({ readonly: true }).filter((l) => ancestorLeaseIds.has(l.id));
  let activeGpuIndex = config.gpuIndex;
  if (activeAncestors.length) {
    const reqPool = request.pool || config.pool;
    const sameTarget = reqPool === 'unified'
      ? activeAncestors[0]
      : activeAncestors.find((l) => (l.gpuIndex ?? 0) === activeGpuIndex);
    if (sameTarget) return { lease: sameTarget, reentrant: true, store };
    // Different --gpu index: probe once to resolve unified pool or out-of-range fallback before deciding
    const { snapshot: probeSnap } = await sample(config, request, deps);
    const resolvedGpu = probeSnap.gpuIndex ?? activeGpuIndex;
    const matched = probeSnap.pool === 'unified'
      ? activeAncestors[0]
      : activeAncestors.find((l) => (l.gpuIndex ?? 0) === resolvedGpu);
    if (matched) return { lease: matched, reentrant: true, store };
    activeGpuIndex = resolvedGpu;
  }

  let ticket = store.createTicket({ name, waiterPid: process.pid, targetPid: pid, gpuIndex: activeGpuIndex, needBytes });
  let lastNotice = null;
  let lastNoticeAt = 0;
  try {
    while (true) {
      let pos = store.queuePosition(ticket.id, { gpuIndex: activeGpuIndex });
      if (pos === -1) {
        ticket = store.createTicket({ name, waiterPid: process.pid, targetPid: pid, gpuIndex: activeGpuIndex, needBytes });
        pos = store.queuePosition(ticket.id, { gpuIndex: activeGpuIndex });
      }

      if (pos > 1) {
        const notice = `${pos}:queued`;
        if ((notice !== lastNotice || nowFn() - lastNoticeAt >= 30_000) && onWait) {
          onWait({ position: pos, gate: { reasons: [{ kind: 'queue', message: `waiting behind ${pos - 1} earlier job(s)` }] } });
          lastNotice = notice;
          lastNoticeAt = nowFn();
        }
        if (deadline !== null && nowFn() >= deadline) throw makeError('GPU_GUARD_TIMEOUT', `Timed out in GPU queue (position ${pos})`, null);
        await sleep(deadline === null ? pollMs : Math.min(pollMs, Math.max(50, deadline - nowFn())));
        continue;
      }

      const { snapshot, adapters } = await sample(config, request, deps);
      const resolvedGpu = snapshot.gpuIndex ?? activeGpuIndex;
      if (resolvedGpu !== activeGpuIndex) {
        activeGpuIndex = resolvedGpu;
        store.updateTicketGpuIndex(ticket.id, resolvedGpu);
        ticket.ticket.gpuIndex = resolvedGpu;
      }
      const parentByPid = await maybeProbeParents(snapshot, store.listLeases({ readonly: true }), deps);
      const res = store.withCoordinatorLock(() => {
        const gpuFilter = snapshot.pool === 'unified' ? null : resolvedGpu;
        const position = store.queuePosition(ticket.id, { gpuIndex: gpuFilter });
        const gate = evaluateGate({
          config, snapshot, leases: store.listLeases(), adapters, request, ancestorLeaseIds, parentByPid,
          selfPids: new Set([process.pid, process.ppid, pid].filter(Boolean)),
          now: nowFn(),
        });
        if (gate.impossible) return { impossible: true, gate };
        if (position === 1 && gate.canAcquire) {
          const lease = store.createLease({
            name, pid, gpuIndex: resolvedGpu, pool: snapshot.pool, needBytes,
            baselineUnmanagedBytes: gate.baselineForNewLease,
            mode, exclusive: mode === 'exclusive', warmupMs,
          });
          store.removeTicket(ticket.id);
          return { acquired: true, lease, gate };
        }
        return { acquired: false, position: position === -1 ? 1 : position, gate };
      });

      if (res.impossible) throw makeError('GPU_GUARD_IMPOSSIBLE', impossibleMessage(res.gate.reasons), res.gate);
      if (res.acquired) return { lease: res.lease, reentrant: false, store, gate: res.gate };
      const notice = `${res.position}:${res.gate.reasons.map((r) => r.kind).join(',')}`;
      if ((notice !== lastNotice || nowFn() - lastNoticeAt >= 30_000) && onWait) {
        onWait(res);
        lastNotice = notice;
        lastNoticeAt = nowFn();
      }
      if (deadline !== null && nowFn() >= deadline) {
        throw makeError('GPU_GUARD_TIMEOUT', `Timed out in GPU queue (position ${res.position}): ${res.gate.reasons.map((r) => r.kind).join(', ') || 'waiting'}`, res.gate);
      }
      await sleep(deadline === null ? pollMs : Math.min(pollMs, Math.max(50, deadline - nowFn())));
    }
  } finally {
    store.removeTicket(ticket.id);
  }
}

export function createSignalForwarder({ child, platform = process.platform, isTTY = Boolean(process.stdin.isTTY), forceKillMs = 5000 }) {
  let winForceKillTimer = null;
  let winSigintCount = 0;
  const forward = (sig) => {
    if (sig === 'SIGINT' && platform === 'win32') {
      // On Windows, the shared console delivers CTRL_C_EVENT to the child directly.
      // Let the child run its own cleanup handler; force-kill on second Ctrl+C or after timeout.
      winSigintCount++;
      if (winSigintCount === 1) {
        winForceKillTimer = setTimeout(() => { if (!child.killed) { try { child.kill(); } catch {} } }, forceKillMs);
        winForceKillTimer.unref?.();
        return;
      }
      if (!child.killed) { try { child.kill(); } catch {} }
      return;
    }
    if (sig === 'SIGINT' && platform !== 'win32' && isTTY) return;
    if (!child.killed) { try { child.kill(sig); } catch {} }
  };
  const cleanup = () => {
    if (winForceKillTimer) { clearTimeout(winForceKillTimer); winForceKillTimer = null; }
  };
  return { forward, cleanup };
}

export async function runGuarded({ config, name, command, request = {}, timeoutMs = null, unload = false, onStatus = null, env = process.env, deps = {} }) {
  const [exe, ...args] = command;
  let spawnExe = exe;
  const cmdHint = () => resolveTrustedBinary('cmd.exe', { platform: 'win32', env }) || 'C:\\Windows\\System32\\cmd.exe';

  if (process.platform === 'win32') {
    const resolved = resolveWindowsRunTarget(exe, { env });
    if (resolved.kind === 'blocked-batch') {
      throw makeError('GPU_GUARD_USAGE', `Direct .cmd/.bat execution is disabled for safety. Wrap explicitly: gpu-guard run -- ${cmdHint()} /d /c ${exe} ...`, null);
    }
    if (resolved.kind === 'not-found') {
      throw makeError('GPU_GUARD_USAGE', `Command not found in PATH: ${exe} (bare commands are not resolved from CWD for safety; pass an explicit relative path like .\\${exe} if intended)`, null);
    }
    spawnExe = resolved.path;
  } else if (/[\\/]/.test(exe) && !fs.existsSync(exe)) {
    throw makeError('GPU_GUARD_USAGE', `Command not found: ${exe}`, null);
  }

  const { lease, reentrant, store } = await acquireLease({
    config, name, pid: process.pid, request, timeoutMs, env, deps,
    onWait: onStatus ? ({ position, gate }) => onStatus(`queued "${name}" (#${position}): ${gate.reasons.map((r) => r.message || r.kind).join('; ') || 'waiting'}`) : null,
  });
  if (onStatus) {
    if (reentrant) {
      const innerNeed = request.needBytes !== undefined ? request.needBytes : config.defaultNeedBytes;
      const advisory = innerNeed > 0 && !(lease.needBytes >= innerNeed)
        ? ` (inner --need ${formatBytes(innerNeed)} is advisory while reusing ancestor lease)`
        : '';
      onStatus(`re-entering ancestor lease "${lease.name}" (gpu=${lease.gpuIndex ?? 0}) for "${name}"${advisory}`);
    } else {
      onStatus(`lease acquired for "${name}" (mode=${lease.mode}${lease.needBytes ? `, need=${formatBytes(lease.needBytes)}` : ''})`);
    }
  }
  const childEnv = { ...env, GPU_GUARD_ANCESTOR_LEASES: appendAncestorLease(env, lease.id) };

  try {
    const exitCode = await new Promise((resolve, reject) => {
      const child = spawn(spawnExe, args, { stdio: 'inherit', env: childEnv, shell: false });
      if (!reentrant && child.pid) {
        try { store.attachChildPid(lease.id, child.pid); } catch (err) {
          if (onStatus) onStatus(`warning: could not record child pid ${child.pid} (${err.message}); wrapper lease remains active`);
        }
      }

      const { forward, cleanup: cleanupTimer } = createSignalForwarder({ child });
      const sigs = process.platform === 'win32' ? ['SIGINT', 'SIGTERM'] : ['SIGINT', 'SIGTERM', 'SIGHUP'];
      for (const s of sigs) process.on(s, forward);
      const cleanup = () => {
        cleanupTimer();
        for (const s of sigs) process.off(s, forward);
      };

      child.on('error', (err) => {
        cleanup();
        if (process.platform === 'win32' && (err.code === 'ENOENT' || err.code === 'EINVAL')) {
          err.message += ` (If running a Windows .cmd/.bat shim such as npm, wrap explicitly with: ${cmdHint()} /d /c ...)`;
        }
        reject(err);
      });
      child.on('exit', (code, sig) => {
        cleanup();
        if (code !== null) resolve(code);
        else {
          const sigNum = sig && os.constants.signals[sig] ? os.constants.signals[sig] : 0;
          resolve(sigNum ? 128 + sigNum : 128);
        }
      });
    });
    return { exitCode, lease, reentrant };
  } finally {
    if (!reentrant) {
      store.releaseLeaseById(lease.id);
      const remaining = store.listLeases({ readonly: true }).length;
      if (remaining === 0) {
        const actions = await unloadAdapters(config, { force: unload, deps: deps.adapterDeps });
        for (const a of actions) {
          if (!a.unloaded && onStatus) onStatus(`warning: ${a.adapter} unload failed${a.error ? ` (${a.error})` : ''}`);
        }
      } else if (unload && onStatus) {
        onStatus(`skipping --unload: ${remaining} other active lease(s) still running`);
      }
    }
  }
}

function splitLeadingEnvAssignments(cmd) {
  let i = 0;
  const len = cmd.length;
  let lastEnd = 0;
  while (i < len) {
    const start = i;
    if (!/[A-Za-z_]/.test(cmd[i])) break;
    i++;
    while (i < len && /[A-Za-z0-9_]/.test(cmd[i])) i++;
    if (i >= len || cmd[i] !== '=') { i = start; break; }
    i++; // skip '='
    let q = null;
    while (i < len) {
      const c = cmd[i];
      if (q === '\'') {
        if (c === '\'') q = null;
        i++;
      } else if (q === '"') {
        if (c === '\\' && i + 1 < len) { i += 2; continue; }
        if (c === '"') q = null;
        i++;
      } else {
        if (c === '\'' || c === '"') { q = c; i++; continue; }
        if (c === '\\' && i + 1 < len) { i += 2; continue; }
        if (/\s/.test(c)) break;
        i++;
      }
    }
    if (q !== null) return null; // unclosed quote
    if (i >= len || !/\s/.test(cmd[i])) break;
    while (i < len && /\s/.test(cmd[i])) i++;
    lastEnd = i;
  }
  if (lastEnd === 0 || lastEnd >= len) return null;
  return { prefix: cmd.slice(0, lastEnd), rest: cmd.slice(lastEnd) };
}

export function evaluateAgentHook(payload, statusResult, config) {
  const cmd = String(payload?.tool_input?.command || payload?.tool_input?.CommandLine || payload?.input?.command || '').trim();
  const matched = findHookMatch(cmd, config);
  if (!matched || !statusResult.busy) return { decision: 'allow' };
  const summary = statusResult.reasons.map((r) => r.message || r.kind).join(', ');
  const isCompound = /(?:&&|\|\||;|\||\r?\n|&|\$\(|`|\(|\))/.test(cmd);
  const envSplit = isCompound ? null : splitLeadingEnvAssignments(cmd);
  const baseCmd = envSplit ? envSplit.rest : cmd;
  const unwrappedInner = baseCmd.replace(/\s+/g, ' ') !== matched.replace(/\s+/g, ' ');
  let suggestion;
  if (isCompound || unwrappedInner) {
    suggestion = `Wrap the GPU command segment with: gpu-guard run --name <job> -- ${matched}`;
  } else if (envSplit) {
    suggestion = `Wrap GPU commands with: ${envSplit.prefix}gpu-guard run --name <job> -- ${envSplit.rest}`;
  } else {
    suggestion = `Wrap GPU commands with: gpu-guard run --name <job> -- ${cmd}`;
  }
  return { decision: 'deny', reason: `[gpu-guard] GPU is currently guarded (${summary}). ${suggestion}` };
}
