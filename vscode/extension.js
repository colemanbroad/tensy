const vscode = require('vscode');
const { LanguageClient } = require('vscode-languageclient/node');

let client;

function activate(context) {
  const command = vscode.workspace.getConfiguration('tensy').get('path') || 'tensy';
  const server = { command, args: ['lsp'] };
  client = new LanguageClient('tensy', 'Tensy', server, {
    documentSelector: [{ scheme: 'file', language: 'tensy' }],
  });
  client.start();
}

function deactivate() {
  return client ? client.stop() : undefined;
}

module.exports = { activate, deactivate };
