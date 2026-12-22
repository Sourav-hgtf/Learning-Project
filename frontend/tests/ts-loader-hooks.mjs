import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

export async function resolve(specifier, context, nextResolve) {
  if (
    (specifier.startsWith('./') || specifier.startsWith('../')) &&
    !path.extname(specifier) &&
    context.parentURL?.startsWith('file://')
  ) {
    const parentDir = path.dirname(fileURLToPath(context.parentURL));
    const tsCandidate = path.resolve(parentDir, `${specifier}.ts`);
    if (fs.existsSync(tsCandidate)) {
      return nextResolve(pathToFileURL(tsCandidate).href, context);
    }
    const indexCandidate = path.resolve(parentDir, specifier, 'index.ts');
    if (fs.existsSync(indexCandidate)) {
      return nextResolve(pathToFileURL(indexCandidate).href, context);
    }
  }
  return nextResolve(specifier, context);
}
