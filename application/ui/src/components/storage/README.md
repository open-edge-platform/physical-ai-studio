# Browser storage

Use `useLocalStorage` for browser preferences and `useSessionStorage` for tab-local drafts.
Outside React, use `localStorageStore` / `sessionStorageStore`. All values are JSON, and the
adapters add `physicalai:` to keys. Legacy formats belong only in the temporary
`src/migrate-browser-storage.ts`, imported before the router starts in `src/index.tsx`.

```tsx
const [hidden, setHidden, failed] = useSessionStorage(`cameraPrompt:${robotId}`, false, parseBoolean);
useStorageWarning(failed, 'This preference will not be kept after a reload.');
```

- Parsers receive decoded `unknown` and return a valid value or `undefined` to use the default.
  `parseString` accepts nonempty strings; `parseBoolean` accepts booleans. Object parsers can
  normalize individual fields without losing the rest of a draft.
- Hooks read once per key and persist edits after React commits, never from state updaters or
  abandoned renders. Defaults are not automatically written. Use `null` for an unset preference.
- Hooks do not synchronize independent consumers or tabs. Mounted state stays authoritative
  when storage fails. The third result reports failure; `useStorageWarning` warns once per mount.
- Imperative reads return `{ value, failed }` and never mutate storage. Writes and removals
  return a success boolean. A failed write removes the old value when possible to prevent stale
  drafts returning on reload. Invalid data reads as the default until it is replaced or cleared.
