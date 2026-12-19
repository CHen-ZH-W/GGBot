import { readFile, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const require = createRequire(import.meta.url);
const here = dirname(fileURLToPath(import.meta.url));
const output = join(here, '../ggbot/channels/webui/static');
await build({
  entryPoints: [join(here, 'src/main.jsx')],
  outfile: join(output, 'ui.js'),
  bundle: true,
  jsx: 'automatic',
  minify: true,
  define: { 'process.env.NODE_ENV': '"production"' },
  legalComments: 'eof',
});
const notices = await Promise.all(
  ['react', 'react-dom', 'scheduler'].map(async (name) => {
    const metadata = require.resolve(name + '/package.json', {
      paths: [dirname(require.resolve('react-dom/package.json'))],
    });
    return name + '\n\n' + (await readFile(join(dirname(metadata), 'LICENSE'), 'utf8')).trim();
  }),
);
await writeFile(join(output, 'ui.LICENSE.txt'), notices.join('\n\n') + '\n');
