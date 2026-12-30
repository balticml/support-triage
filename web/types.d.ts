// Browser APIs the widget feature-detects that TypeScript's DOM library does not declare yet.
// Only for `tsc --checkJs` (see ../jsconfig.json); not part of the vendored widget.
interface Navigator {
  gpu?: unknown;
  deviceMemory?: number;
}
