export function activityInfo(text, tool) {
  const raw = (tool || text || '').trim();
  let names = [];
  const toolMatch = text && text.match(/^Executing tools:\s*(.+)$/i);
  if (toolMatch) {
    names = toolMatch[1]
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
  } else if (tool) {
    names = String(tool)
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
  }

  const lowerNames = names.map((n) => n.toLowerCase());
  let kind = 'work';
  let label = 'Working';
  if (lowerNames.some((n) => n.startsWith('mcp_') || n.includes('mcp'))) {
    kind = 'mcp';
    label = 'MCP';
  } else if (
    lowerNames.some((n) => n.startsWith('paper_') || n.startsWith('watcher_') || n.includes('research'))
  ) {
    kind = 'research';
    label = 'Research';
  } else if (names.length) {
    kind = 'tool';
    label = 'Tool';
  }

  let display = raw || 'Working';
  if (toolMatch && names.length) display = names.join(', ');
  if (!toolMatch && tool && names.length) display = names.join(', ');
  return { kind, label, display };
}
