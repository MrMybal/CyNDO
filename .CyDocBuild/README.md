# Documentation toolchain

The manual uses **CyDoc 0.2.0**, built from the upstream `v0.2.0` tag
(`dd4e7dd2e0372871ae4540d6fb4d4508b0be5924`). Its original npm package is
retained at `vendor/cydoc-0.2.0.tgz`; the lockfile records its integrity.
CyDoc is not installed from an unrelated npm registry package.

From this directory, with Node.js 22+:

```sh
npm ci
npm run build
npm run check
```

Both commands regenerate `../Documentation/`. Edit `manual/en/` first and
translate the matching pages in `manual/fr/`, keeping page IDs, explicit
anchors and revision numbers consistent. Do not edit generated output.
The build requires the `assets/` directory, even with no media enabled.

Distribute the whole `Documentation/` folder. Open `Documentation.html`
directly from disk. This workspace and `node_modules/` are not needed by readers.

The dependency's MIT license is included in its package and the generated
notices; it does not replace CyNDO's license.
