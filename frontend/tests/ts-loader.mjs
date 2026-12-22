import fs from 'node:fs';
import { register } from 'node:module';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

if (import.meta.url) {
  register(new URL('./ts-loader-hooks.mjs', import.meta.url));
}
