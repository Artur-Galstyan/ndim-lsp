use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, RwLock as StdRwLock};
use std::time::{Duration, Instant};

use tokio::sync::{RwLock, watch};
use tower_lsp::jsonrpc::{Error, Result};
use tower_lsp::lsp_types::{
    CodeAction, CodeActionKind, CodeActionOptions, CodeActionOrCommand, CodeActionParams,
    CodeActionProviderCapability, CodeActionResponse, ConfigurationItem, Diagnostic,
    DiagnosticRelatedInformation, DiagnosticSeverity, DidChangeConfigurationParams,
    DidChangeTextDocumentParams, DidChangeWatchedFilesParams,
    DidChangeWatchedFilesRegistrationOptions, DidChangeWorkspaceFoldersParams,
    DidCloseTextDocumentParams, DidOpenTextDocumentParams, DidSaveTextDocumentParams,
    DocumentChanges, DocumentHighlight, DocumentHighlightKind, DocumentHighlightParams,
    FileSystemWatcher, GlobPattern, GotoDefinitionParams,
    GotoDefinitionResponse, Hover, HoverContents, HoverParams, HoverProviderCapability,
    InitializeParams, InitializeResult, InitializedParams, InlayHint, InlayHintKind, InlayHintLabel, InlayHintParams,
    InlayHintTooltip, Location, MarkupContent, MarkupKind, MessageType, NumberOrString, OneOf,
    PrepareRenameResponse, ReferenceParams, RenameOptions, RenameParams,
    TextDocumentPositionParams,
    OptionalVersionedTextDocumentIdentifier, Position, TextDocumentContentChangeEvent, PositionEncodingKind, Range, Registration,
    SaveOptions, ServerCapabilities, TextDocumentEdit, TextDocumentSyncCapability, TextDocumentSyncKind,
    TextDocumentSyncOptions, TextDocumentSyncSaveOptions, TextEdit, Url, WorkspaceEdit, WorkspaceFoldersServerCapabilities, WorkspaceServerCapabilities,
};
use tower_lsp::{Client, LanguageServer, LspService, Server};
use tree_sitter::{Parser, Tree};

use ndim_lsp::{
    LayerShapeAnalysis, ResolutionCache, ShapeError, ShapeErrorKind, UnitMemo,
    analyze_layer_shapes, analyze_layer_shapes_with_memo, clear_resolution_cache,
    first_analysis_difference, first_tree_difference, new_resolution_cache, reparse, with_document,
};

mod check;
mod sync;

use sync::{Encoding, LineIndex, Pace, Run, apply_changes};

/// Longest quiet time after a change before its text is analyzed. `Pace`
/// shortens it for a document with a known, low analysis cost.
const DEBOUNCE: Duration = Duration::from_millis(150);

/// `NDIM_VERIFY_INCREMENTAL=1`: compare each incremental result with a fresh one.
static VERIFY: LazyLock<bool> =
    LazyLock::new(|| std::env::var_os("NDIM_VERIFY_INCREMENTAL").is_some_and(|v| v == "1"));

/// The section of the client settings for this server.
const SETTINGS_SECTION: &str = "ndim-lsp";
const SETTINGS_KEYS: [&str; 4] = [
    "diagnostic_severity",
    "approximation_severity",
    "inlay_hints",
    "inlay_hints_max_length",
];

/// Editor options, from `initializationOptions` and later from
/// `workspace/didChangeConfiguration`.
#[derive(Clone, Copy, PartialEq)]
pub struct Settings {
    /// Severity for `ShapeErrorKind::Mismatch` diagnostics.
    diagnostic_severity: DiagnosticSeverity,
    /// Severity for `ShapeErrorKind::Approximation` diagnostics. It does not
    /// depend on `diagnostic_severity`.
    approximation_severity: DiagnosticSeverity,
    inlay_hints: bool,
    /// Longest hint label in chars. 0 means no limit.
    inlay_hints_max_length: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            diagnostic_severity: DiagnosticSeverity::ERROR,
            approximation_severity: DiagnosticSeverity::WARNING,
            inlay_hints: true,
            inlay_hints_max_length: 0,
        }
    }
}

impl Settings {
    /// These settings with the keys of `opts` applied. An absent key keeps its
    /// value, and an invalid value gives the default.
    fn updated(self, opts: &serde_json::Value) -> Settings {
        let default = Settings::default();
        let severity = |key, current, default| {
            if opts.get(key).is_some() {
                parse_severity(opts, key, default)
            } else {
                current
            }
        };
        Settings {
            diagnostic_severity: severity(
                "diagnostic_severity",
                self.diagnostic_severity,
                default.diagnostic_severity,
            ),
            approximation_severity: severity(
                "approximation_severity",
                self.approximation_severity,
                default.approximation_severity,
            ),
            inlay_hints: opts.get("inlay_hints").map_or(self.inlay_hints, |v| {
                v.as_bool().unwrap_or(default.inlay_hints)
            }),
            inlay_hints_max_length: opts
                .get("inlay_hints_max_length")
                .map_or(self.inlay_hints_max_length, |v| {
                    v.as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .unwrap_or(default.inlay_hints_max_length)
                }),
        }
    }
}

/// The object with our keys in a settings value: under `SETTINGS_SECTION`, or
/// at the top level.
fn settings_section(value: &serde_json::Value) -> Option<&serde_json::Value> {
    let has_keys = |v: &&serde_json::Value| SETTINGS_KEYS.iter().any(|k| v.get(k).is_some());
    value
        .get(SETTINGS_SECTION)
        .filter(has_keys)
        .or(Some(value).filter(has_keys))
}

/// `label` in at most `max` chars, with an ellipsis if it was cut. 0 is no limit.
fn truncate_label(label: String, max: usize) -> String {
    if max == 0 || label.chars().count() <= max {
        return label;
    }
    let end = label.char_indices().nth(max - 1).map_or(0, |(i, _)| i);
    format!("{}…", &label[..end])
}

/// Analysis plus the exact text/tree it was computed from, so hover and
/// inlay hints reuse the parse instead of re-parsing per request.
#[derive(Clone)]
pub struct CachedAnalysis {
    pub analysis: Arc<LayerShapeAnalysis>,
    pub text: Arc<str>,
    pub tree: Arc<Tree>,
    /// The LSP lines of `text`.
    pub lines: Arc<LineIndex>,
    /// The top-level statements this analysis left to the next one to reuse.
    pub memo: Arc<UnitMemo>,
    /// The file texts that imports read, per path.
    pub reads: Arc<Reads>,
    pub version: i32,
    pub rev: u64,
}

impl CachedAnalysis {
    fn lines(&self, enc: Encoding) -> Lines<'_> {
        Lines { text: &self.text, index: &self.lines, enc }
    }
}

/// Positions in one analyzed text: tree-sitter bytes to LSP positions and back.
struct Lines<'a> {
    text: &'a str,
    index: &'a LineIndex,
    enc: Encoding,
}

impl Lines<'_> {
    fn position(&self, byte: usize) -> Position {
        self.index.position(self.text, byte, self.enc)
    }

    fn range(&self, ts: tree_sitter::Range) -> Range {
        Range::new(self.position(ts.start_byte), self.position(ts.end_byte))
    }

    fn offset(&self, position: &Position) -> Option<usize> {
        self.index.offset(self.text, *position, self.enc)
    }
}

/// The texts of the open documents that an analysis reads imports from.
pub type Buffers = HashMap<PathBuf, Arc<str>>;

/// Each file an analysis read, with the editor text it got. `None`: it read
/// the disk.
pub type Reads = HashMap<PathBuf, Option<Arc<str>>>;

/// One text snapshot of an open document. `rev` is unique per text write, so
/// results keyed on it can never belong to a closed or replaced text.
#[derive(Clone)]
pub struct Document {
    text: Arc<str>,
    version: i32,
    rev: u64,
    /// Analysis of this text may start at this time (the debounce deadline).
    ready_at: Instant,
    /// The quiet time chosen for this text.
    debounce: Duration,
    /// False after a change message was dropped: the text is not the editor's
    /// text. It gives no analysis until a full-text change arrives.
    in_sync: bool,
}

/// All state of one open document.
pub struct DocState {
    doc: Document,
    /// The newest analysis committed for this URI: the cache entry for its
    /// rev, and the base of the next incremental parse and analysis.
    committed: Option<CachedAnalysis>,
    /// One analysis runs at a time per URI. A later one waits here, and skips
    /// the work if newer text arrived meanwhile.
    gate: Arc<tokio::sync::Mutex<()>>,
    /// Analysis cost, which sets the debounce.
    pace: Pace,
}

/// What `Backend::change_document` did with a change message.
enum Change {
    Stored(u64),
    Stale,
    /// The message was dropped and the document is out of sync. `first`: it
    /// was in sync before.
    Unusable { rev: u64, first: bool },
}

type Inflight = Mutex<HashMap<(Url, u64), watch::Receiver<Option<Option<CachedAnalysis>>>>>;

/// Every field is shared, so a clone can move into a spawned task.
#[derive(Clone)]
pub struct Backend {
    pub client: Client,
    /// Text and version change together under one lock, in message order:
    /// the handlers that write them never await. No await holds this lock.
    pub documents: Arc<StdRwLock<HashMap<Url, DocState>>>,
    pub next_rev: Arc<AtomicU64>,
    pub workspace_roots: Arc<StdRwLock<Vec<PathBuf>>>,
    /// Single-flight: one running analysis per (URI, rev); every caller for
    /// that text waits on it. Apart from `documents`: a running analysis
    /// outlives a close, and `files_changed` asks if any analysis runs.
    pub inflight: Arc<Inflight>,
    /// Session-lifetime cache for resolved import targets.
    /// Keyed on (import-path-segments, search-roots-fingerprint).
    /// Invalidated when workspace folders change.
    pub resolution_cache: Arc<ResolutionCache>,
    /// A publication holds a read lock until it sends, so diagnostics with an
    /// old severity cannot arrive after those of a new one.
    pub settings: Arc<RwLock<Settings>>,
    /// Counts `workspace/didChangeConfiguration` notifications: a pull reply
    /// is old if a newer notification arrived.
    pub settings_changes: Arc<AtomicU64>,
    /// The client accepts `workspace/didChangeWatchedFiles` registration.
    pub can_watch_files: Arc<AtomicBool>,
    /// The client accepts `workspace/inlayHint/refresh`.
    pub can_refresh_hints: Arc<AtomicBool>,
    /// The client accepts `workspace/configuration`.
    pub can_pull_settings: Arc<AtomicBool>,
    /// The client accepts versioned edits (`documentChanges`) in a workspace edit.
    pub can_version_edits: Arc<AtomicBool>,
    /// The client offered UTF-8 positions, and the server chose them.
    pub utf8: Arc<AtomicBool>,
}

#[tower_lsp::async_trait]
impl LanguageServer for Backend {
    async fn initialize(&self, params: InitializeParams) -> Result<InitializeResult> {
        // Seed workspace roots from the initial workspace folders
        if let Some(folders) = params.workspace_folders {
            let roots: Vec<PathBuf> = folders
                .into_iter()
                .filter_map(|f| f.uri.to_file_path().ok())
                .collect();
            *self.workspace_roots.write().unwrap() = roots;
        }

        if let Some(ws) = params.capabilities.workspace.as_ref() {
            let watch = ws
                .did_change_watched_files
                .as_ref()
                .and_then(|c| c.dynamic_registration);
            self.can_watch_files
                .store(watch == Some(true), Ordering::Relaxed);
            let refresh = ws.inlay_hint.as_ref().and_then(|c| c.refresh_support);
            self.can_refresh_hints
                .store(refresh == Some(true), Ordering::Relaxed);
            self.can_pull_settings
                .store(ws.configuration == Some(true), Ordering::Relaxed);
            let versioned = ws.workspace_edit.as_ref().and_then(|c| c.document_changes);
            self.can_version_edits
                .store(versioned == Some(true), Ordering::Relaxed);
        }
        let utf8 = params
            .capabilities
            .general
            .as_ref()
            .and_then(|g| g.position_encodings.as_ref())
            .is_some_and(|kinds| kinds.contains(&PositionEncodingKind::UTF8));
        self.utf8.store(utf8, Ordering::Relaxed);

        if let Some(opts) = params.initialization_options.as_ref() {
            *self.settings.write().await = Settings::default().updated(opts);
        }

        Ok(InitializeResult {
            capabilities: ServerCapabilities {
                position_encoding: Some(if utf8 {
                    PositionEncodingKind::UTF8
                } else {
                    PositionEncodingKind::UTF16
                }),
                text_document_sync: Some(TextDocumentSyncCapability::Options(
                    TextDocumentSyncOptions {
                        open_close: Some(true),
                        change: Some(TextDocumentSyncKind::INCREMENTAL),
                        save: Some(TextDocumentSyncSaveOptions::SaveOptions(SaveOptions {
                            include_text: Some(true),
                        })),
                        ..Default::default()
                    },
                )),
                hover_provider: Some(HoverProviderCapability::Simple(true)),
                inlay_hint_provider: Some(OneOf::Left(true)),
                definition_provider: Some(OneOf::Left(true)),
                references_provider: Some(OneOf::Left(true)),
                document_highlight_provider: Some(OneOf::Left(true)),
                rename_provider: Some(OneOf::Right(RenameOptions {
                    prepare_provider: Some(true),
                    work_done_progress_options: Default::default(),
                })),
                code_action_provider: Some(CodeActionProviderCapability::Options(
                    CodeActionOptions {
                        code_action_kinds: Some(vec![CodeActionKind::QUICKFIX]),
                        resolve_provider: Some(false),
                        ..Default::default()
                    },
                )),
                workspace: Some(WorkspaceServerCapabilities {
                    workspace_folders: Some(WorkspaceFoldersServerCapabilities {
                        supported: Some(true),
                        change_notifications: Some(OneOf::Left(true)),
                    }),
                    file_operations: None,
                }),
                ..Default::default()
            },
            ..Default::default()
        })
    }

    async fn initialized(&self, _: InitializedParams) {
        if !self.can_watch_files.load(Ordering::Relaxed) {
            return;
        }
        let options = DidChangeWatchedFilesRegistrationOptions {
            watchers: vec![FileSystemWatcher {
                glob_pattern: GlobPattern::String("**/*.py".to_string()),
                kind: None,
            }],
        };
        let registration = Registration {
            id: "ndim-watch-python".to_string(),
            method: "workspace/didChangeWatchedFiles".to_string(),
            register_options: serde_json::to_value(options).ok(),
        };
        if let Err(e) = self.client.register_capability(vec![registration]).await {
            self.client
                .log_message(MessageType::WARNING, format!("file watch failed: {e}"))
                .await;
        }
    }

    async fn shutdown(&self) -> Result<()> {
        Ok(())
    }

    async fn did_open(&self, params: DidOpenTextDocumentParams) {
        // The write comes first: no await may let a later change overtake it.
        let doc = params.text_document;
        if let Some(state) = self.documents.write().unwrap().get_mut(&doc.uri) {
            state.pace = Pace::default();
        }
        let differs = differs_from_disk(&doc.uri, &doc.text);
        if let Some(rev) = self.set_document(&doc.uri, doc.text, doc.version, Duration::ZERO, false)
        {
            if differs {
                self.buffer_changed(&doc.uri);
            }
            self.spawn_publish(doc.uri, rev);
        }
        self.client
            .log_message(MessageType::INFO, "File opened")
            .await;
    }

    async fn did_change(&self, params: DidChangeTextDocumentParams) {
        let uri = params.text_document.uri;
        // No await before the write: handlers start in message order, so the
        // newest text always wins. The analysis runs in its own task after
        // the debounce, so this handler does not hold a concurrency slot.
        match self.change_document(&uri, params.text_document.version, &params.content_changes) {
            Change::Stored(rev) => {
                self.buffer_changed(&uri);
                self.spawn_publish(uri, rev);
            }
            Change::Stale => {}
            Change::Unusable { rev, first } => {
                self.buffer_changed(&uri);
                self.spawn_publish(uri, rev);
                if first {
                    self.client
                        .log_message(
                            MessageType::WARNING,
                            "change dropped: a range does not fit the stored text",
                        )
                        .await;
                }
            }
        }
    }

    async fn did_save(&self, params: DidSaveTextDocumentParams) {
        let uri = params.text_document.uri;
        if let Some(rev) = params.text.and_then(|text| self.resync(&uri, text)) {
            self.buffer_changed(&uri);
            self.spawn_publish(uri.clone(), rev);
            self.refresh_inlay_hints();
        }
        if let Ok(path) = uri.to_file_path() {
            self.files_changed(&[path]);
        }
    }

    async fn did_change_watched_files(&self, params: DidChangeWatchedFilesParams) {
        let paths: Vec<PathBuf> = params
            .changes
            .iter()
            .filter_map(|c| c.uri.to_file_path().ok())
            .collect();
        self.files_changed(&paths);
    }

    async fn did_close(&self, params: DidCloseTextDocumentParams) {
        let uri = &params.text_document.uri;
        // Evict all per-document state so long-lived sessions don't leak.
        // An analysis still running finds no matching text and drops itself.
        let closed = self.documents.write().unwrap().remove(uri);
        if closed.is_some_and(|s| s.doc.in_sync && differs_from_disk(uri, &s.doc.text)) {
            self.buffer_changed(uri);
        }
        // Clear any diagnostics the client may still be showing.
        self.client
            .publish_diagnostics(uri.clone(), Vec::new(), None)
            .await;
    }

    async fn did_change_configuration(&self, params: DidChangeConfigurationParams) {
        let change = self.settings_changes.fetch_add(1, Ordering::Relaxed) + 1;
        if let Some(section) = settings_section(&params.settings) {
            self.apply_settings(section).await;
        } else if self.can_pull_settings.load(Ordering::Relaxed) {
            // In a task of its own: a client that does not reply holds no slot.
            let this = self.clone();
            tokio::spawn(async move { this.pull_settings(change).await });
        }
    }

    async fn did_change_workspace_folders(&self, params: DidChangeWorkspaceFoldersParams) {
        {
            let mut lock = self.workspace_roots.write().unwrap();

            // Remove folders that were removed
            for removed in &params.event.removed {
                if let Ok(path) = removed.uri.to_file_path() {
                    lock.retain(|p| p != &path);
                }
            }

            // Add folders that were added
            for added in params.event.added {
                if let Ok(path) = added.uri.to_file_path()
                    && !lock.contains(&path)
                {
                    lock.push(path);
                }
            }
        }

        // Workspace roots changed → site-packages may have shifted.
        // Clear the resolution cache so stale entries don't survive, and
        // analyze the open documents again with the new roots.
        clear_resolution_cache(&self.resolution_cache);
        self.reanalyze_open_documents();
    }

    async fn hover(&self, params: HoverParams) -> Result<Option<Hover>> {
        let uri = params.text_document_position_params.text_document.uri;
        let pos = params.text_document_position_params.position;
        if self.document(&uri).is_none() {
            return Ok(None);
        }
        self.on_hover(&uri, &pos).await
    }

    async fn inlay_hint(&self, params: InlayHintParams) -> Result<Option<Vec<InlayHint>>> {
        let uri = params.text_document.uri;
        let visible_range = params.range;
        if self.document(&uri).is_none() {
            return Ok(None);
        }
        let settings = *self.settings.read().await;
        if !settings.inlay_hints {
            return Ok(Some(Vec::new()));
        }
        Ok(self
            .compute_inlay_hints(&uri, &visible_range, settings.inlay_hints_max_length)
            .await)
    }

    async fn goto_definition(
        &self,
        params: GotoDefinitionParams,
    ) -> Result<Option<GotoDefinitionResponse>> {
        let uri = params.text_document_position_params.text_document.uri;
        let position = params.text_document_position_params.position;
        self.on_goto_definition(&uri, &position).await
    }

    async fn references(&self, params: ReferenceParams) -> Result<Option<Vec<Location>>> {
        let uri = params.text_document_position.text_document.uri;
        let position = params.text_document_position.position;
        let Some(cached) = self.get_current_analysis(&uri).await else {
            return Ok(None);
        };
        let lines = cached.lines(self.encoding());
        let Some(dim) = dimension_at(&cached.analysis.scopes, &lines, &position) else {
            return Ok(None);
        };
        let skip = usize::from(!params.context.include_declaration);
        Ok(Some(
            dim.sites[skip..]
                .iter()
                .map(|r| Location::new(uri.clone(), lines.range(*r)))
                .collect(),
        ))
    }

    async fn document_highlight(
        &self,
        params: DocumentHighlightParams,
    ) -> Result<Option<Vec<DocumentHighlight>>> {
        let uri = params.text_document_position_params.text_document.uri;
        let position = params.text_document_position_params.position;
        let Some(cached) = self.get_current_analysis(&uri).await else {
            return Ok(None);
        };
        let lines = cached.lines(self.encoding());
        let Some(dim) = dimension_at(&cached.analysis.scopes, &lines, &position) else {
            return Ok(None);
        };
        Ok(Some(
            dim.sites
                .iter()
                .map(|r| DocumentHighlight {
                    range: lines.range(*r),
                    kind: Some(DocumentHighlightKind::TEXT),
                })
                .collect(),
        ))
    }

    async fn prepare_rename(
        &self,
        params: TextDocumentPositionParams,
    ) -> Result<Option<PrepareRenameResponse>> {
        let Some(cached) = self.get_current_analysis(&params.text_document.uri).await else {
            return Ok(None);
        };
        let lines = cached.lines(self.encoding());
        Ok(dimension_at(&cached.analysis.scopes, &lines, &params.position)
            .map(|dim| PrepareRenameResponse::Range(lines.range(dim.current))))
    }

    async fn rename(&self, params: RenameParams) -> Result<Option<WorkspaceEdit>> {
        let uri = params.text_document_position.text_document.uri;
        let position = params.text_document_position.position;
        let Some(cached) = self.get_current_analysis(&uri).await else {
            return Ok(None);
        };
        let lines = cached.lines(self.encoding());
        let Some(dim) = dimension_at(&cached.analysis.scopes, &lines, &position) else {
            return Ok(None);
        };
        let new_name = params.new_name;
        if let Some(reason) = rename_error(&dim, &new_name) {
            return Err(Error::invalid_params(reason));
        }
        let edits = dim
            .sites
            .iter()
            .map(|r| TextEdit::new(lines.range(*r), new_name.clone()))
            .collect();
        let versioned = self.can_version_edits.load(Ordering::Relaxed);
        Ok(Some(workspace_edit(&uri, versioned.then_some(cached.version), edits)))
    }

    async fn code_action(&self, params: CodeActionParams) -> Result<Option<CodeActionResponse>> {
        let uri = params.text_document.uri;
        let Some(cached) = self.get_current_analysis(&uri).await else {
            return Ok(None);
        };
        Ok(Some(transpose_quick_fixes(
            &cached.analysis,
            &cached.lines(self.encoding()),
            &uri,
            cached.version,
            &params.range,
            params.context.only.as_deref(),
        )))
    }
}

impl Backend {
    fn encoding(&self) -> Encoding {
        if self.utf8.load(Ordering::Relaxed) {
            Encoding::Utf8
        } else {
            Encoding::Utf16
        }
    }

    fn document(&self, uri: &Url) -> Option<Document> {
        self.documents.read().unwrap().get(uri).map(|s| s.doc.clone())
    }

    /// Files changed on disk. If an import resolution depended on one, the
    /// cache is dropped and every open document is analyzed again: the cache
    /// does not record which document used which file, so this is the safe set.
    fn files_changed(&self, paths: &[PathBuf]) {
        let dropped = self.resolution_cache.revalidate(paths);
        // A resolution that is running may have read the old file before it
        // was tracked: its analysis is stale even if nothing was dropped.
        let running = !paths.is_empty() && !self.inflight.lock().unwrap().is_empty();
        if dropped || running {
            self.reanalyze_open_documents();
        }
    }

    /// The text that imports of `uri` read changed: its editor buffer was
    /// opened, changed, or closed. The cache entries that read the file are
    /// dropped, and the documents that may depend on it are analyzed again
    /// after their debounce: all of them if the cache dropped an entry (the
    /// cache does not record which document used which file), else the ones
    /// whose last analysis read the file. Their cost is kept: the run costs
    /// what an edit of the helper costs them, and sets their debounce.
    fn buffer_changed(&self, uri: &Url) {
        let Ok(path) = uri.to_file_path() else {
            return;
        };
        let all = self.resolution_cache.buffer_changed(&path);
        let mut revs = Vec::new();
        let mut docs = self.documents.write().unwrap();
        for (other, state) in docs.iter_mut() {
            let reads = state.committed.as_ref().is_some_and(|c| c.reads.contains_key(&path));
            if other == uri || !(all || reads) {
                continue;
            }
            let debounce = state.pace.debounce();
            state.doc.rev = self.next_rev.fetch_add(1, Ordering::Relaxed);
            state.doc.ready_at = Instant::now() + debounce;
            state.doc.debounce = debounce;
            revs.push((other.clone(), state.doc.rev));
        }
        drop(docs);
        if revs.is_empty() {
            return;
        }
        for (other, rev) in revs {
            self.spawn_publish(other, rev);
        }
        self.refresh_inlay_hints();
    }

    /// The texts of the open documents, for the imports of one analysis.
    fn buffers(&self) -> Buffers {
        self.documents
            .read()
            .unwrap()
            .iter()
            .filter(|(_, s)| s.doc.in_sync)
            .filter_map(|(uri, s)| Some((uri.to_file_path().ok()?, s.doc.text.clone())))
            .collect()
    }

    /// Ask the client for the settings. The reply is dropped if a notification
    /// newer than `change` arrived.
    async fn pull_settings(&self, change: u64) {
        let item = ConfigurationItem {
            scope_uri: None,
            section: Some(SETTINGS_SECTION.to_string()),
        };
        let values = match self.client.configuration(vec![item]).await {
            Ok(values) => values,
            Err(e) => {
                self.client
                    .log_message(MessageType::WARNING, format!("settings pull failed: {e}"))
                    .await;
                return;
            }
        };
        if self.settings_changes.load(Ordering::Relaxed) != change {
            return;
        }
        if let Some(section) = values.first().and_then(settings_section) {
            self.apply_settings(section).await;
        }
    }

    /// Apply `section`. No option changes an analysis, so a change republishes
    /// the cached ones. A document with no cached result for its text has a
    /// publication that is not complete, and that one reads the new settings.
    async fn apply_settings(&self, section: &serde_json::Value) {
        {
            let mut settings = self.settings.write().await;
            let next = settings.updated(section);
            if next == *settings {
                return;
            }
            *settings = next;
        }
        let open: Vec<(Url, u64)> = self
            .documents
            .read()
            .unwrap()
            .iter()
            .map(|(uri, s)| (uri.clone(), s.doc.rev))
            .collect();
        for (uri, rev) in open {
            if self.cache_hit(&uri, rev).is_some() {
                self.spawn_publish(uri, rev);
            }
        }
        self.refresh_inlay_hints();
    }

    fn refresh_inlay_hints(&self) {
        if self.can_refresh_hints.load(Ordering::Relaxed) {
            let client = self.client.clone();
            tokio::spawn(async move {
                let _ = client.inlay_hint_refresh().await;
            });
        }
    }

    /// New revs for every open document, then an analysis and a publication
    /// for each, so no result built before this call is used again.
    fn reanalyze_open_documents(&self) {
        let now = Instant::now();
        let mut revs = Vec::new();
        let mut docs = self.documents.write().unwrap();
        for (uri, state) in docs.iter_mut() {
            state.doc.rev = self.next_rev.fetch_add(1, Ordering::Relaxed);
            state.doc.ready_at = now;
            revs.push((uri.clone(), state.doc.rev));
        }
        if let Some(forced_rev) = revs.iter().map(|(_, rev)| *rev).max() {
            for state in docs.values_mut() {
                state.pace.reset(forced_rev);
            }
        }
        drop(docs);
        for (uri, rev) in revs {
            self.spawn_publish(uri, rev);
        }
        self.refresh_inlay_hints();
    }

    /// Store new text. `monotonic` drops a version older than the stored one.
    /// Returns the new rev, or `None` if the write was dropped.
    fn set_document(
        &self,
        uri: &Url,
        text: String,
        version: i32,
        debounce: Duration,
        monotonic: bool,
    ) -> Option<u64> {
        let mut docs = self.documents.write().unwrap();
        if monotonic && docs.get(uri).is_some_and(|s| s.doc.version > version) {
            return None;
        }
        Some(self.store(&mut docs, uri, text, version, debounce))
    }

    fn store(
        &self,
        docs: &mut HashMap<Url, DocState>,
        uri: &Url,
        text: String,
        version: i32,
        debounce: Duration,
    ) -> u64 {
        let rev = self.next_rev.fetch_add(1, Ordering::Relaxed);
        let doc = Document {
            text: Arc::from(text),
            version,
            rev,
            ready_at: Instant::now() + debounce,
            debounce,
            in_sync: true,
        };
        match docs.get_mut(uri) {
            Some(state) => state.doc = doc,
            None => {
                let (committed, gate, pace) = Default::default();
                docs.insert(uri.clone(), DocState { doc, committed, gate, pace });
            }
        }
        rev
    }

    /// The text of a save message is the editor's text: it repairs a document
    /// that is out of sync.
    fn resync(&self, uri: &Url, text: String) -> Option<u64> {
        let mut docs = self.documents.write().unwrap();
        let version = docs.get(uri).filter(|s| !s.doc.in_sync)?.doc.version;
        Some(self.store(&mut docs, uri, text, version, Duration::ZERO))
    }

    /// Apply a change message to the stored text, under the write lock.
    /// A stale version, or a range that does not fit, leaves the document as
    /// it was.
    fn change_document(
        &self,
        uri: &Url,
        version: i32,
        changes: &[TextDocumentContentChangeEvent],
    ) -> Change {
        let mut docs = self.documents.write().unwrap();
        let current = docs.get(uri).map(|s| &s.doc);
        if current.is_some_and(|d| d.version > version) {
            return Change::Stale;
        }
        let resync = changes.iter().any(|c| c.range.is_none());
        let text = if current.is_some_and(|d| !d.in_sync) && !resync {
            None
        } else {
            apply_changes(current.map(|d| &*d.text), changes, self.encoding())
        };
        let Some(text) = text else {
            let Some(doc) = current else {
                return Change::Stale;
            };
            let (text, first) = (doc.text.to_string(), doc.in_sync);
            let rev = self.store(&mut docs, uri, text, version, Duration::ZERO);
            docs.get_mut(uri).unwrap().doc.in_sync = false;
            return Change::Unusable { rev, first };
        };
        let debounce = docs.get(uri).map_or(DEBOUNCE, |s| s.pace.debounce());
        Change::Stored(self.store(&mut docs, uri, text, version, debounce))
    }

    fn cache_hit(&self, uri: &Url, rev: u64) -> Option<CachedAnalysis> {
        let docs = self.documents.read().unwrap();
        docs.get(uri)?.committed.as_ref().filter(|c| c.rev == rev).cloned()
    }

    fn is_current(&self, uri: &Url, rev: u64) -> bool {
        self.document(uri).is_some_and(|d| d.rev == rev)
    }

    /// Analysis of the newest text, and nothing else: `None` if the document
    /// is closed, the analysis failed, or newer text arrived while this call
    /// waited. A request that needs fresh data waits out the debounce, then
    /// shares the one analysis with the diagnostics task and other requests.
    async fn get_analysis(&self, uri: &Url) -> Option<CachedAnalysis> {
        let doc = self.document(uri).filter(|d| d.in_sync)?;
        if let Some(hit) = self.cache_hit(uri, doc.rev) {
            return Some(hit);
        }
        let wait = doc.ready_at.saturating_duration_since(Instant::now());
        if !wait.is_zero() {
            tokio::time::sleep(wait).await;
            if !self.is_current(uri, doc.rev) {
                return None;
            }
        }
        self.join_analysis(uri, &doc).await
    }

    /// `get_analysis`, but `None` if the text moved on before the caller can
    /// use the result (its byte and line positions would be wrong).
    async fn get_current_analysis(&self, uri: &Url) -> Option<CachedAnalysis> {
        let cached = self.get_analysis(uri).await?;
        self.is_current(uri, cached.rev).then_some(cached)
    }

    async fn join_analysis(&self, uri: &Url, doc: &Document) -> Option<CachedAnalysis> {
        let mut rx = {
            let mut inflight = self.inflight.lock().unwrap();
            // Checked under the lock: a finished task fills the cache before it
            // leaves `inflight`, so a miss here means no result exists yet.
            if let Some(hit) = self.cache_hit(uri, doc.rev) {
                return Some(hit);
            }
            let key = (uri.clone(), doc.rev);
            match inflight.get(&key) {
                Some(rx) => rx.clone(),
                None => {
                    let (tx, rx) = watch::channel(None);
                    inflight.insert(key, rx.clone());
                    let this = self.clone();
                    let (uri, doc) = (uri.clone(), doc.clone());
                    tokio::spawn(async move { this.run_analysis(uri, doc, tx).await });
                    rx
                }
            }
        };
        let done = rx.wait_for(|v| v.is_some()).await.ok()?.clone();
        done.flatten()
    }

    /// The one analysis for (`uri`, `doc.rev`). CPU work runs on the blocking
    /// pool so the runtime threads keep reading input.
    async fn run_analysis(
        self,
        uri: Url,
        doc: Document,
        tx: watch::Sender<Option<Option<CachedAnalysis>>>,
    ) {
        let gate = self
            .documents
            .read()
            .unwrap()
            .get(&uri)
            .map(|s| s.gate.clone())
            .unwrap_or_default();
        let _turn = gate.lock().await;
        if !self.is_current(&uri, doc.rev) {
            self.inflight.lock().unwrap().remove(&(uri, doc.rev));
            let _ = tx.send(Some(None));
            return;
        }
        let t_total = Instant::now();
        let roots = self.workspace_roots.read().unwrap().clone();
        let resolution_cache = self.resolution_cache.clone();
        let text = doc.text.clone();
        let base = self.documents.read().unwrap().get(&uri).and_then(|s| s.committed.clone());
        let had_base = base.is_some();
        let document = uri.to_file_path().ok();
        let buffers = self.buffers();
        let run = tokio::task::spawn_blocking(move || {
            with_document(document.as_deref(), || {
                compute_analysis(&text, base.as_ref(), &roots, &resolution_cache, &buffers)
            })
        })
        .await;

        let mut sample = None;
        let result = match run {
            Ok(Ok(run)) => {
                if let Some(diff) = &run.mismatch {
                    self.client
                        .log_message(
                            MessageType::ERROR,
                            format!("incremental mismatch, used the fresh result: {diff}"),
                        )
                        .await;
                }
                let wall = t_total.elapsed();
                let total_ms = wall.as_millis();
                let stats = run.memo.stats();
                let kind = if !had_base || (stats.propagate_full && stats.units > 1) {
                    Run::Whole
                } else {
                    Run::Incremental
                };
                sample = Some((wall, kind));
                self.client
                    .log_message(
                        MessageType::INFO,
                        format!(
                            "analysis: total={}ms parse={}ms roots={}ms analyze={}ms \
                             | memo={}/{}u text={}B roots={} reads={}/{}B res_cache_entries={} hits={} misses={} debounce={}ms",
                            total_ms,
                            run.parse_ms,
                            run.roots_ms,
                            run.analyze_ms,
                            stats.syntax_hits,
                            stats.units,
                            doc.text.len(),
                            run.search_roots,
                            run.read_count,
                            run.read_bytes,
                            self.resolution_cache.map.read().unwrap().len(),
                            self.resolution_cache.hits.load(Ordering::Relaxed),
                            self.resolution_cache.misses.load(Ordering::Relaxed),
                            doc.debounce.as_secs_f64() * 1000.0,
                        ),
                    )
                    .await;
                Some(CachedAnalysis {
                    analysis: Arc::new(run.analysis),
                    text: doc.text.clone(),
                    tree: Arc::new(run.tree),
                    lines: Arc::new(run.lines),
                    memo: Arc::new(run.memo),
                    reads: Arc::new(run.reads),
                    version: doc.version,
                    rev: doc.rev,
                })
            }
            Ok(Err(msg)) => {
                self.client
                    .log_message(MessageType::WARNING, format!("analysis failed: {}", msg))
                    .await;
                None
            }
            Err(e) => {
                self.client
                    .log_message(MessageType::ERROR, format!("analysis panicked: {e}"))
                    .await;
                None
            }
        };

        // Cache only if this is still the newest text; a stale entry would
        // never be read and a closed document must not be re-populated.
        if let Some(cached) = &result
            && let Some(rev) = self.commit(&uri, cached)
        {
            self.spawn_publish(uri.clone(), rev);
        }
        if let Some(state) = self.documents.write().unwrap().get_mut(&uri) {
            match sample {
                _ if result.is_none() => state.pace.failed(),
                Some((wall, kind)) => state.pace.sampled(doc.rev, wall, kind),
                None => {}
            }
        }
        self.inflight.lock().unwrap().remove(&(uri, doc.rev));
        let _ = tx.send(Some(result));
    }

    /// Keep `cached` as the newest result for `uri`, and as the base of the
    /// next incremental parse, if its text is still the newest. A result for
    /// old text, or for a closed document, changes no state. A result that
    /// read a file whose editor text changed since is not kept: the document
    /// gets a new rev after its debounce, which is returned.
    fn commit(&self, uri: &Url, cached: &CachedAnalysis) -> Option<u64> {
        let mut docs = self.documents.write().unwrap();
        let current = reads_current(&docs, &cached.reads);
        let state = docs.get_mut(uri).filter(|s| s.doc.rev == cached.rev)?;
        if current {
            state.committed = Some(cached.clone());
            return None;
        }
        let debounce = state.pace.debounce();
        state.doc.rev = self.next_rev.fetch_add(1, Ordering::Relaxed);
        state.doc.ready_at = Instant::now() + debounce;
        state.doc.debounce = debounce;
        Some(state.doc.rev)
    }

    /// Publish diagnostics for `rev` in a task of its own, after the debounce.
    fn spawn_publish(&self, uri: Url, rev: u64) {
        let this = self.clone();
        tokio::spawn(async move { this.publish_diagnostics_for(&uri, rev).await });
    }

    /// Analyze (or hit the cache) and publish diagnostics, but only if `rev`
    /// is still the newest text when the result is ready.
    async fn publish_diagnostics_for(&self, uri: &Url, rev: u64) {
        let cached = self.get_analysis(uri).await;
        let settings = self.settings.read().await;
        let Some(doc) = self.document(uri) else {
            return;
        };
        if doc.rev != rev {
            return;
        }
        let diagnostics: Vec<Diagnostic> = match &cached {
            Some(cached) if cached.rev == rev => cached
                .analysis
                .errors
                .iter()
                .cloned()
                .map(|e| {
                    shape_error_to_diagnostic(
                        e,
                        uri,
                        &cached.lines(self.encoding()),
                        settings.diagnostic_severity,
                        settings.approximation_severity,
                    )
                })
                .collect(),
            Some(_) => return,
            None => Vec::new(),
        };

        self.client
            .publish_diagnostics(uri.clone(), diagnostics, Some(doc.version))
            .await;
    }

    async fn compute_inlay_hints(
        &self,
        uri: &Url,
        visible_range: &Range,
        max_length: usize,
    ) -> Option<Vec<InlayHint>> {
        let t_total = Instant::now();

        // Snapshot cache state *before* `get_current_analysis` populates it on
        // miss, so the telemetry below actually distinguishes hits from misses.
        let was_cached = {
            let doc = self.document(uri)?;
            self.cache_hit(uri, doc.rev).is_some()
        };

        let cached = self.get_current_analysis(uri).await?;
        let analysis = &cached.analysis;

        let enc = self.encoding();

        let t_build = Instant::now();
        let mut hints: Vec<InlayHint> = Vec::new();
        let mut seen: HashSet<(u32, String)> = HashSet::new();

        // One hint per (non-annotated) assignment site, in source order, so a
        // reassigned variable shows its shape at each line (issue #28).
        for rec in &analysis.assignment_shapes {
            if rec.name.starts_with('_') {
                continue;
            }
            let line = assignment_line(&cached, rec.line, &rec.name);
            if line < visible_range.start.line || line > visible_range.end.line {
                continue;
            }

            if !seen.insert((line, rec.name.clone())) {
                continue;
            }

            let label = if rec.shape.is_empty() {
                ": Scalar".to_string()
            } else {
                format!(": [{}]", rec.shape.join(", "))
            };
            let char_pos = cached.lines.line_length(&cached.text, line, enc).unwrap_or(0);
            // Same text hover shows for this variable (e.g. `x: Float[Array,
            // "batch features"]"`), so both surfaces stay consistent.
            let tooltip = InlayHintTooltip::String(format_hover(&rec.name, &rec.shape));

            hints.push(InlayHint {
                position: Position {
                    line,
                    character: char_pos,
                },
                label: InlayHintLabel::String(truncate_label(label, max_length)),
                kind: Some(InlayHintKind::TYPE),
                text_edits: None,
                tooltip: Some(tooltip),
                padding_left: None,
                padding_right: Some(true),
                data: None,
            });
        }

        let build_ms = t_build.elapsed().as_millis();
        let total_ms = t_total.elapsed().as_millis();
        self.client
            .log_message(
                MessageType::INFO,
                format!(
                    "inlay_hint: total={}ms build={}ms cached={} \
                     | hints={} scopes={} visible={}..{}",
                    total_ms,
                    build_ms,
                    was_cached,
                    hints.len(),
                    analysis.scopes.len(),
                    visible_range.start.line,
                    visible_range.end.line,
                ),
            )
            .await;

        Some(hints)
    }

    async fn on_hover(&self, uri: &Url, pos: &Position) -> Result<Option<Hover>> {
        let t_total = Instant::now();

        // Snapshot cache state *before* `get_current_analysis` may populate it
        // on miss, so telemetry distinguishes hits from misses.
        let Some(doc) = self.document(uri) else {
            return Ok(None);
        };
        let was_cached = self.cache_hit(uri, doc.rev).is_some();

        // The cached snapshot carries the text and tree the analysis was
        // computed from, so `cursor_byte` and `analysis.scopes` byte ranges
        // are consistent by construction — no re-parse per hover. A text
        // change while waiting returns `None`; the editor will re-request.
        let Some(cached) = self.get_current_analysis(uri).await else {
            return Ok(None);
        };
        let root = cached.tree.root_node();
        let lines = cached.lines(self.encoding());
        let Some(cursor_byte) = lines.offset(pos) else {
            return Ok(None);
        };
        let Some((node, var_name, shape)) =
            hover_shape(&cached.analysis, root, &cached.text, cursor_byte)
        else {
            return Ok(None);
        };
        let total_ms = t_total.elapsed().as_millis();
        self.client
            .log_message(
                MessageType::INFO,
                format!(
                    "hover '{}': total={}ms cached={}",
                    var_name, total_ms, was_cached,
                ),
            )
            .await;

        let hover_content = format_hover(&var_name, &shape);
        let hover_range = lines.range(node.range());

        Ok(Some(Hover {
            contents: HoverContents::Markup(MarkupContent {
                kind: MarkupKind::Markdown,
                value: format!("```python\n{}\n```", hover_content),
            }),
            range: Some(hover_range),
        }))
    }

    async fn on_goto_definition(
        &self,
        uri: &Url,
        position: &Position,
    ) -> Result<Option<GotoDefinitionResponse>> {
        let Some(cached) = self.get_current_analysis(uri).await else {
            return Ok(None);
        };
        let lines = cached.lines(self.encoding());
        let Some(range) = find_dimension_definition(&cached.analysis.scopes, &lines, position)
        else {
            return Ok(None);
        };
        Ok(Some(GotoDefinitionResponse::Scalar(Location {
            uri: uri.clone(),
            range: lines.range(range),
        })))
    }
}

/// The name under `byte` and its shape at that point: a variable read or
/// write, or a parameter. An attribute name, a keyword argument name, an
/// import, and an annotation give nothing.
fn hover_shape<'t>(
    analysis: &LayerShapeAnalysis,
    root: tree_sitter::Node<'t>,
    text: &str,
    byte: usize,
) -> Option<(tree_sitter::Node<'t>, String, Vec<String>)> {
    let node = root.descendant_for_byte_range(byte, byte)?;
    if node.kind() != "identifier" || !is_variable_name(node) {
        return None;
    }
    let name = node.utf8_text(text.as_bytes()).ok()?.to_string();
    let shape = shape_at(analysis, root, text, node, &name)?;
    Some((node, name, shape))
}

fn is_variable_name(node: tree_sitter::Node) -> bool {
    let Some(parent) = node.parent() else {
        return true;
    };
    let is_field = |field: &str| parent.child_by_field_name(field) == Some(node);
    let mut up = Some(parent);
    while let Some(n) = up {
        if matches!(
            n.kind(),
            "type" | "dotted_name" | "aliased_import" | "import_statement" | "import_from_statement"
                | "decorator" | "global_statement" | "nonlocal_statement"
        ) {
            return false;
        }
        up = n.parent();
    }
    match parent.kind() {
        "attribute" => !is_field("attribute"),
        "keyword_argument" => !is_field("name"),
        "function_definition" | "class_definition" => !is_field("name"),
        _ => true,
    }
}

/// The statement that `node` (an identifier) binds a name in, and the byte
/// from which the new binding holds. `None` for a read.
fn binding_of(node: tree_sitter::Node) -> Option<(tree_sitter::Node, usize)> {
    let mut child = node;
    let mut parent = node.parent()?;
    while matches!(
        parent.kind(),
        "pattern_list" | "tuple_pattern" | "list_pattern" | "tuple" | "list"
            | "parenthesized_expression" | "list_splat_pattern"
    ) {
        child = parent;
        parent = parent.parent()?;
    }
    let is_field = |field: &str| parent.child_by_field_name(field) == Some(child);
    match parent.kind() {
        "assignment" | "augmented_assignment" if is_field("left") => {
            Some((parent, parent.end_byte()))
        }
        "named_expression" if is_field("name") => Some((parent, parent.end_byte())),
        "for_statement" if is_field("left") => {
            Some((parent, parent.child_by_field_name("right")?.end_byte()))
        }
        "as_pattern_target" => Some((parent, parent.end_byte())),
        _ => None,
    }
}

/// The identifiers that bind `name` in the scope `scope`, in source order,
/// with their statements and the bytes from which they hold.
fn binding_sites<'t>(
    analysis: &LayerShapeAnalysis,
    root: tree_sitter::Node<'t>,
    text: &str,
    scope: &ndim_lsp::FunctionShapeScope,
    name: &str,
) -> Vec<(tree_sitter::Node<'t>, tree_sitter::Node<'t>, usize)> {
    let mut sites = Vec::new();
    let mut cursor = root.walk();
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        if node.end_byte() <= scope.start_byte || node.start_byte() >= scope.end_byte {
            continue;
        }
        if node.kind() == "identifier" {
            if node.utf8_text(text.as_bytes()) == Ok(name)
                && ndim_lsp::scope_for_byte(&analysis.scopes, node.start_byte())
                    .is_some_and(|s| std::ptr::eq(s, scope))
                && let Some((statement, from)) = binding_of(node)
            {
                sites.push((node, statement, from));
            }
            continue;
        }
        if matches!(node.kind(), "lambda" | "list_comprehension" | "set_comprehension"
            | "dictionary_comprehension" | "generator_expression")
        {
            continue;
        }
        let children: Vec<_> = node.children(&mut cursor).collect();
        stack.extend(children.into_iter().rev());
    }
    sites
}

/// The shape of the variable `name` at `node`. A name bound in the scope of
/// the cursor takes the shape of the assignment that holds there, as the
/// inlay hint of that assignment shows. A name with no binding in that scope
/// takes the scope shape (a parameter, or a name of an outer scope).
fn shape_at(
    analysis: &LayerShapeAnalysis,
    root: tree_sitter::Node,
    text: &str,
    node: tree_sitter::Node,
    name: &str,
) -> Option<Vec<String>> {
    let byte = node.start_byte();
    let scope = ndim_lsp::scope_for_byte(&analysis.scopes, byte)?;
    let sites = binding_sites(analysis, root, text, scope, name);
    if sites.is_empty() {
        return find_shape_for_variable(&analysis.scopes, byte, name);
    }
    let chosen = sites
        .iter()
        .rposition(|(site, _, _)| *site == node)
        .or_else(|| sites.iter().rposition(|(_, _, from)| *from <= byte));
    let Some(chosen) = chosen else {
        // Read before the first binding: only a parameter has a shape here.
        if !scope.all_params.iter().any(|p| p == name) {
            return None;
        }
        let mut dims: Vec<_> = scope
            .dimension_sites
            .iter()
            .filter(|d| d.binding.as_deref() == Some(name))
            .collect();
        dims.sort_by_key(|d| d.axis);
        return (!dims.is_empty()).then(|| dims.iter().map(|d| d.value.clone()).collect());
    };
    // In a loop, a binding later in the body can reach the cursor too.
    let mut up = node.parent();
    while let Some(n) = up {
        if matches!(n.kind(), "for_statement" | "while_statement")
            && sites[chosen + 1..]
                .iter()
                .any(|(site, _, _)| n.start_byte() <= site.start_byte() && site.end_byte() <= n.end_byte())
        {
            return None;
        }
        up = n.parent();
    }
    let (_, statement, _) = sites[chosen];
    let row = statement.start_position().row as u32;
    if let Some(record) = analysis
        .assignment_shapes
        .iter()
        .find(|r| r.line == row && r.name == name)
    {
        return Some(record.shape.clone());
    }
    // An annotated or untracked binding: the scope shape holds after the
    // last binding only.
    if chosen + 1 == sites.len() {
        return scope.shapes.get(name).cloned();
    }
    None
}

/// Whether the text of the file of `uri` on disk is not `text`.
fn differs_from_disk(uri: &Url, text: &str) -> bool {
    uri.to_file_path()
        .is_ok_and(|path| std::fs::read_to_string(path).ok().as_deref() != Some(text))
}

/// Whether each file in `reads` still gives the text that the analysis read:
/// the same editor text, or the disk while no editor text differs from it.
fn reads_current(docs: &HashMap<Url, DocState>, reads: &Reads) -> bool {
    if reads.is_empty() {
        return true;
    }
    let buffers: HashMap<PathBuf, &Arc<str>> = docs
        .iter()
        .filter(|(_, s)| s.doc.in_sync)
        .filter_map(|(uri, s)| Some((uri.to_file_path().ok()?, &s.doc.text)))
        .collect();
    reads.iter().all(|(path, read)| match (read, buffers.get(path)) {
        (Some(read), Some(now)) => Arc::ptr_eq(read, now) || read == *now,
        (None, None) => true,
        (Some(read), None) => std::fs::read_to_string(path).ok().as_deref() == Some(&**read),
        (None, Some(now)) => std::fs::read_to_string(path).ok().as_deref() == Some(&***now),
    })
}

/// Walk from the innermost scope containing `cursor_byte` outward until a
/// shape entry for `var_name` is found, then return a clone of it.
fn find_shape_for_variable(
    scopes: &[ndim_lsp::FunctionShapeScope],
    cursor_byte: usize,
    var_name: &str,
) -> Option<Vec<String>> {
    // Collect all enclosing scope indices, ordered innermost-first.
    let mut enclosing: Vec<usize> = Vec::new();
    for (i, scope) in scopes.iter().enumerate() {
        if scope.start_byte <= cursor_byte && cursor_byte < scope.end_byte {
            enclosing.push(i);
        }
    }
    // Sort innermost-first: smallest byte span first, tie-break by later index
    // (mirrors scope_index_for_byte logic).
    enclosing.sort_by(|&a, &b| {
        let size_a = scopes[a].end_byte - scopes[a].start_byte;
        let size_b = scopes[b].end_byte - scopes[b].start_byte;
        size_a.cmp(&size_b).then_with(|| b.cmp(&a))
    });

    for idx in enclosing {
        if let Some(shape) = scopes[idx].shapes.get(var_name) {
            return Some(shape.clone());
        }
    }
    None
}

fn is_symbolic_dimension(value: &str) -> bool {
    let mut chars = value.chars();
    matches!(chars.next(), Some(c) if c.is_alphabetic() || c == '_')
        && chars.all(|c| c.is_alphanumeric() || c == '_')
}

/// A symbolic dimension name in an annotation string and every annotation
/// site of the same name in its function scope.
struct DimensionName {
    value: String,
    /// The site under the cursor.
    current: tree_sitter::Range,
    /// All sites, in source order. The first is the definition.
    sites: Vec<tree_sitter::Range>,
    /// The other dimension names of the scope.
    others: HashSet<String>,
    /// A dimension expression of the scope (`n*2`, `*n`) reads the name.
    in_expression: bool,
}

fn dimension_at(
    scopes: &[ndim_lsp::FunctionShapeScope],
    lines: &Lines,
    position: &Position,
) -> Option<DimensionName> {
    let byte = lines.offset(position)?;
    let scope = ndim_lsp::scope_for_byte(scopes, byte)?;
    let current = scope
        .dimension_sites
        .iter()
        .find(|site| site.range.start_byte <= byte && byte < site.range.end_byte)?;
    if !is_symbolic_dimension(&current.value) {
        return None;
    }
    let mut sites: Vec<_> = scope
        .dimension_sites
        .iter()
        .filter(|site| site.value == current.value)
        .map(|site| site.range)
        .collect();
    sites.sort_by_key(|r| r.start_byte);
    sites.dedup_by_key(|r| r.start_byte);
    let in_expression = scope.dimension_sites.iter().any(|site| {
        site.value != current.value
            && site
                .value
                .split(|c: char| !(c.is_alphanumeric() || c == '_'))
                .any(|token| token == current.value)
    });
    Some(DimensionName {
        in_expression,
        value: current.value.clone(),
        current: current.range,
        sites,
        others: scope
            .dimension_sites
            .iter()
            .filter(|site| site.value != current.value)
            .map(|site| site.value.clone())
            .collect(),
    })
}

fn find_dimension_definition(
    scopes: &[ndim_lsp::FunctionShapeScope],
    lines: &Lines,
    position: &Position,
) -> Option<tree_sitter::Range> {
    dimension_at(scopes, lines, position).map(|dim| dim.sites[0])
}

/// Why `dim` cannot get the name `new_name`, or `None` if it can. The new name
/// must be a simple dimension name, keep a leading `_` (an unchecked
/// dimension) as it was, and not merge with another name of the scope.
fn rename_error(dim: &DimensionName, new_name: &str) -> Option<String> {
    if !is_symbolic_dimension(new_name) || new_name == "_" {
        return Some(format!("`{new_name}` is not a simple dimension name"));
    }
    if new_name.starts_with('_') != dim.value.starts_with('_') {
        return Some("a leading `_` marks an unchecked dimension: keep it as it is".to_string());
    }
    if dim.in_expression {
        return Some(format!("`{}` is used in a dimension expression", dim.value));
    }
    if dim.others.contains(new_name) {
        return Some(format!("`{new_name}` is already a dimension in this function"));
    }
    None
}

/// Edits of one document, versioned if `version` is set.
fn workspace_edit(uri: &Url, version: Option<i32>, edits: Vec<TextEdit>) -> WorkspaceEdit {
    match version {
        Some(version) => WorkspaceEdit {
            document_changes: Some(DocumentChanges::Edits(vec![TextDocumentEdit {
                text_document: OptionalVersionedTextDocumentIdentifier::new(uri.clone(), version),
                edits: edits.into_iter().map(OneOf::Left).collect(),
            }])),
            ..Default::default()
        },
        None => WorkspaceEdit {
            changes: Some(HashMap::from([(uri.clone(), edits)])),
            ..Default::default()
        },
    }
}

fn position_is_before_or_equal(left: &Position, right: &Position) -> bool {
    left.line < right.line || (left.line == right.line && left.character <= right.character)
}

fn ranges_intersect(left: &Range, right: &Range) -> bool {
    position_is_before_or_equal(&left.start, &right.end)
        && position_is_before_or_equal(&right.start, &left.end)
}

fn transpose_quick_fixes(
    analysis: &LayerShapeAnalysis,
    lines: &Lines,
    uri: &Url,
    version: i32,
    requested_range: &Range,
    only: Option<&[CodeActionKind]>,
) -> CodeActionResponse {
    if only.is_some_and(|kinds| {
        !kinds
            .iter()
            .any(|kind| kind.as_str() == CodeActionKind::QUICKFIX.as_str())
    }) {
        return Vec::new();
    }

    let mut actions = Vec::new();
    for error in &analysis.errors {
        let Some(ndim_lsp::ShapeFix::AppendTranspose {
            expression_range,
            operand_range,
        }) = error.fix.as_ref()
        else {
            continue;
        };
        let error_range = lines.range(error.range);
        let expression_range = lines.range(*expression_range);
        if !ranges_intersect(requested_range, &error_range)
            && !ranges_intersect(requested_range, &expression_range)
        {
            continue;
        }
        let position = lines.position(operand_range.end_byte);
        let edit = TextEdit {
            range: Range {
                start: position,
                end: position,
            },
            new_text: ".T".to_string(),
        };
        let workspace_edit = workspace_edit(uri, Some(version), vec![edit]);
        actions.push(CodeActionOrCommand::CodeAction(CodeAction {
            title: "Append .T to the right operand".to_string(),
            kind: Some(CodeActionKind::QUICKFIX),
            edit: Some(workspace_edit),
            is_preferred: Some(true),
            ..Default::default()
        }));
    }
    actions
}

/// Format the variable name and shape into a Python-annotated string.
/// Example: `x: Float[Array, "batch features"]`
/// Scalar (zero-rank) shapes render as `x: Scalar`.
fn format_hover(var_name: &str, shape: &[String]) -> String {
    if shape.is_empty() {
        format!("{}: Scalar", var_name)
    } else {
        let dims = shape.join(" ");
        format!("{}: Float[Array, \"{}\"]", var_name, dims)
    }
}


/// The LSP line of the target `name` on the tree-sitter row `row`. A tree-sitter row holds more than one
/// LSP line after a lone `\r`: the line of the target on that row counts.
fn assignment_line(cached: &CachedAnalysis, row: u32, name: &str) -> u32 {
    let lines = cached.lines.row_lines(row as usize);
    if lines.len() <= 1 {
        return lines.start;
    }
    let (row, start, end) = (row as usize, tree_sitter::Point::new(row as usize, 0), tree_sitter::Point::new(row as usize + 1, 0));
    let root = cached.tree.root_node();
    let mut cursor = root.walk();
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        if node.end_position() <= start || node.start_position() >= end {
            continue;
        }
        if node.kind() == "identifier"
            && node.start_position().row == row
            && node.utf8_text(cached.text.as_bytes()) == Ok(name)
            && binding_of(node).is_some()
        {
            return cached.lines.position(&cached.text, node.start_byte(), Encoding::Utf16).line;
        }
        let children: Vec<_> = node.children(&mut cursor).collect();
        stack.extend(children.into_iter().rev());
    }
    lines.start
}

/// Map a settings value at `key` to a diagnostic severity.
/// Unknown / missing / malformed -> `default`. Used for both
/// `diagnostic_severity` (Mismatch errors, defaults to ERROR) and
/// `approximation_severity` (Approximation errors, defaults to WARNING) —
/// the two are independent settings, not one derived from the other.
fn parse_severity(
    opts: &serde_json::Value,
    key: &str,
    default: DiagnosticSeverity,
) -> DiagnosticSeverity {
    match opts
        .get(key)
        .and_then(|v| v.as_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("error") => DiagnosticSeverity::ERROR,
        Some("warning") => DiagnosticSeverity::WARNING,
        Some("information") => DiagnosticSeverity::INFORMATION,
        Some("hint") => DiagnosticSeverity::HINT,
        _ => default,
    }
}

/// Resolve a `ShapeError` to a diagnostic, picking severity by `error.kind`:
/// `Mismatch` uses `mismatch_severity` (the `diagnostic_severity` option,
/// defaults to ERROR); `Approximation` uses `approximation_severity`
/// (the option of that name, defaults to WARNING).
/// `error.related` (e.g. the other operand's node range in a binary-op
/// mismatch) becomes a single-entry `related_information`, anchored at
/// `uri` (the document the diagnostic itself belongs to — `ShapeError`'s
/// range doesn't carry a URI of its own).
fn shape_error_to_diagnostic(
    error: ShapeError,
    uri: &Url,
    lines: &Lines,
    mismatch_severity: DiagnosticSeverity,
    approximation_severity: DiagnosticSeverity,
) -> Diagnostic {
    let severity = match error.kind {
        ShapeErrorKind::Mismatch => mismatch_severity,
        ShapeErrorKind::Approximation => approximation_severity,
    };
    let related_information = error.related.map(|(range, message)| {
        vec![DiagnosticRelatedInformation {
            location: Location {
                uri: uri.clone(),
                range: lines.range(range),
            },
            message,
        }]
    });
    Diagnostic {
        range: lines.range(error.range),
        severity: Some(severity),
        source: Some("ndim-lsp".to_string()),
        message: if error.variable.is_empty() {
            error.message
        } else {
            format!("{}: {}", error.variable, error.message)
        },
        code: Some(NumberOrString::String(error_code(error.kind).to_string())),
        related_information,
        ..Default::default()
    }
}

/// A stable diagnostic code for each kind of shape error.
fn error_code(kind: ShapeErrorKind) -> &'static str {
    match kind {
        ShapeErrorKind::Mismatch => "shape-mismatch",
        ShapeErrorKind::Approximation => "shape-approximation",
    }
}

/// Statically discover Python `site-packages` directories without invoking
/// Python or shelling out. Probes (in priority order):
///
/// 1. `$VIRTUAL_ENV`
/// 2. `$CONDA_PREFIX`
/// 3. `<workspace>/.venv` and `<workspace>/venv` for each workspace root
///
/// For each candidate venv root, looks for `lib/python*/site-packages`
/// (Unix/macOS) and `Lib/site-packages` (Windows). Only existing paths are
/// returned. Duplicates are collapsed by canonical path so a symlinked
/// `.venv` does not double-count against its target. Never panics; IO errors
/// are silently ignored.
fn python_site_packages_roots(workspace_roots: &[PathBuf]) -> Vec<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();

    let mut probe_venv = |venv_root: PathBuf| {
        // Unix/macOS layout: <venv>/lib/python*/site-packages
        let lib = venv_root.join("lib");
        if let Ok(entries) = std::fs::read_dir(&lib) {
            for entry in entries.flatten() {
                let name = entry.file_name();
                if name.to_string_lossy().starts_with("python") {
                    let site = entry.path().join("site-packages");
                    if site.exists() {
                        candidates.push(site);
                    }
                }
            }
        }
        // Windows layout: <venv>/Lib/site-packages
        let win = venv_root.join("Lib").join("site-packages");
        if win.exists() {
            candidates.push(win);
        }
    };

    if let Ok(v) = std::env::var("VIRTUAL_ENV")
        && !v.is_empty()
    {
        probe_venv(PathBuf::from(v));
    }
    if let Ok(v) = std::env::var("CONDA_PREFIX")
        && !v.is_empty()
    {
        probe_venv(PathBuf::from(v));
    }
    for root in workspace_roots {
        probe_venv(root.join(".venv"));
        probe_venv(root.join("venv"));
    }

    let mut seen: HashSet<PathBuf> = HashSet::new();
    let mut result: Vec<PathBuf> = Vec::new();
    for c in candidates {
        let key = std::fs::canonicalize(&c).unwrap_or_else(|_| c.clone());
        if seen.insert(key) {
            result.push(c);
        }
    }
    result
}

/// `roots`, each followed by its `src` directory when that exists and is not
/// a package itself (the `src` layout of a project).
fn with_src_layout(roots: &[PathBuf]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for root in roots {
        out.push(root.clone());
        let src = root.join("src");
        if src.is_dir() && !src.join("__init__.py").exists() {
            out.push(src);
        }
    }
    out
}

struct AnalysisRun {
    analysis: LayerShapeAnalysis,
    tree: Tree,
    lines: LineIndex,
    parse_ms: u128,
    roots_ms: u128,
    analyze_ms: u128,
    memo: UnitMemo,
    /// `NDIM_VERIFY_INCREMENTAL` found the incremental result unequal to the
    /// fresh one: the first difference. The run holds the fresh result.
    mismatch: Option<String>,
    search_roots: usize,
    read_count: usize,
    read_bytes: usize,
    reads: Reads,
}

/// Parse and analyze `text`. Pure CPU and file reads: call from a blocking
/// thread.
fn compute_analysis(
    text: &str,
    base: Option<&CachedAnalysis>,
    workspace_roots: &[PathBuf],
    resolution_cache: &ResolutionCache,
    buffers: &Buffers,
) -> std::result::Result<AnalysisRun, String> {
    let t_roots = Instant::now();
    let mut search_roots = with_src_layout(workspace_roots);
    search_roots.extend(python_site_packages_roots(workspace_roots));
    let roots_ms = t_roots.elapsed().as_millis();
    let mut run = analyze_text(text, base, &search_roots, resolution_cache, buffers, *VERIFY)?;
    run.roots_ms = roots_ms;
    Ok(run)
}

/// Parse and analyze `text` from `base`. With `verify` (for a text that has a
/// base) a fresh parse and a fresh analysis follow the incremental ones, and
/// replace a result that differs.
fn analyze_text(
    text: &str,
    base: Option<&CachedAnalysis>,
    search_roots: &[PathBuf],
    resolution_cache: &ResolutionCache,
    buffers: &Buffers,
    verify: bool,
) -> std::result::Result<AnalysisRun, String> {
    let verify = verify && base.is_some();
    let mut parser = Parser::new();
    parser
        .set_language(&tree_sitter_python::LANGUAGE.into())
        .map_err(|e| e.to_string())?;
    let t_parse = Instant::now();
    let mut tree = base
        .and_then(|b| reparse(&mut parser, &b.text, &b.tree, text))
        .or_else(|| parser.parse(text, None))
        .ok_or("parse failed")?;
    let mut mismatch = None;
    if verify {
        let fresh = parser.parse(text, None).ok_or("parse failed")?;
        mismatch = first_tree_difference(&tree, &fresh);
        if let Some(diff) = &mismatch {
            if cfg!(test) {
                panic!("incremental parse differs from fresh: {diff}");
            }
            tree = fresh;
        }
    }
    let parse_ms = t_parse.elapsed().as_millis();

    let read_count = AtomicUsize::new(0);
    let read_bytes = AtomicUsize::new(0);
    let reads = Mutex::new(Reads::new());
    // An open document gives its editor text, any other file its disk text.
    let read_file = |path: &PathBuf| {
        let buffer = buffers.get(path);
        reads.lock().unwrap().insert(path.clone(), buffer.cloned());
        let result = match buffer {
            Some(text) => Some(text.to_string()),
            None => std::fs::read_to_string(path).ok(),
        };
        if let Some(ref s) = result {
            read_count.fetch_add(1, Ordering::Relaxed);
            read_bytes.fetch_add(s.len(), Ordering::Relaxed);
        }
        result
    };

    let t_analyze = Instant::now();
    let mut memo = UnitMemo::default();
    let mut analysis = match base {
        // The first analysis of a text builds no memo: opening a file stays as
        // fast as before. The first edit builds it, as it analyzes every unit.
        None => analyze_layer_shapes(
            tree.root_node(),
            text,
            search_roots,
            read_file,
            8,
            Some(resolution_cache),
        )?,
        Some(base) => {
            memo = UnitMemo::clone(&base.memo);
            analyze_layer_shapes_with_memo(
                tree.root_node(),
                text,
                search_roots,
                read_file,
                8,
                Some(resolution_cache),
                &mut memo,
            )?
        }
    };
    let analyze_ms = t_analyze.elapsed().as_millis();
    let (read_count, read_bytes) = (read_count.load(Ordering::Relaxed), read_bytes.load(Ordering::Relaxed));
    if verify {
        let fresh_tree = parser.parse(text, None).ok_or("parse failed")?;
        let fresh = analyze_layer_shapes(
            fresh_tree.root_node(),
            text,
            search_roots,
            read_file,
            8,
            Some(resolution_cache),
        )?;
        if let Some(diff) = first_analysis_difference(&analysis, &fresh) {
            if cfg!(test) {
                panic!("incremental analysis differs from fresh: {diff}");
            }
            mismatch.get_or_insert(format!("analysis {diff}"));
            analysis = fresh;
            tree = fresh_tree;
            memo = UnitMemo::default();
        }
    }
    Ok(AnalysisRun {
        analysis,
        tree,
        lines: LineIndex::new(text),
        parse_ms,
        roots_ms: 0,
        analyze_ms,
        memo,
        mismatch,
        search_roots: search_roots.len(),
        read_count,
        read_bytes,
        reads: reads.into_inner().unwrap(),
    })
}

fn new_backend(client: Client) -> Backend {
    Backend {
        client,
        documents: Default::default(),
        next_rev: Default::default(),
        workspace_roots: Default::default(),
        inflight: Default::default(),
        resolution_cache: new_resolution_cache(),
        settings: Default::default(),
        settings_changes: Default::default(),
        can_watch_files: Default::default(),
        can_refresh_hints: Default::default(),
        can_pull_settings: Default::default(),
        can_version_edits: Default::default(),
        utf8: Default::default(),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|a| a == "check") {
        std::process::exit(check::run(&args[1..]));
    }
    serve();
}

#[tokio::main]
async fn serve() {
    let stdin = tokio::io::stdin();
    let stdout = tokio::io::stdout();

    let (service, socket) = LspService::new(new_backend);

    // Requests that wait for the debounce hold a slot: keep enough free for
    // notifications and shutdown.
    Server::new(stdin, stdout, socket)
        .concurrency_level(32)
        .serve(service)
        .await;
    // Do not wait for a running analysis on the blocking pool.
    std::process::exit(0);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines<'a>(text: &'a str, index: &'a LineIndex) -> Lines<'a> {
        Lines { text, index, enc: Encoding::Utf16 }
    }

    fn ts_range_to_lsp_range(text: &str, ts: tree_sitter::Range) -> Range {
        lines(text, &LineIndex::new(text)).range(ts)
    }

    fn lsp_position_to_byte(text: &str, position: &Position) -> Option<usize> {
        lines(text, &LineIndex::new(text)).offset(position)
    }

    fn line_lengths_in_range(text: &str, start: u32, end: u32) -> HashMap<u32, u32> {
        let index = LineIndex::new(text);
        (start..=end)
            .filter_map(|l| Some((l, index.line_length(text, l, Encoding::Utf16)?)))
            .collect()
    }

    fn analyze(code: &str) -> LayerShapeAnalysis {
        let mut parser = Parser::new();
        parser
            .set_language(&tree_sitter_python::LANGUAGE.into())
            .unwrap();
        let tree = parser.parse(code, None).unwrap();
        analyze_layer_shapes(tree.root_node(), code, &[], |_| None, 5, None).unwrap()
    }

    #[test]
    fn parse_severity_maps_values() {
        use serde_json::json;
        let key = "diagnostic_severity";
        let default = DiagnosticSeverity::ERROR;
        assert_eq!(
            parse_severity(&json!({"diagnostic_severity": "warning"}), key, default),
            DiagnosticSeverity::WARNING
        );
        assert_eq!(
            parse_severity(&json!({"diagnostic_severity": "ERROR"}), key, default),
            DiagnosticSeverity::ERROR
        );
        assert_eq!(
            parse_severity(&json!({"diagnostic_severity": "information"}), key, default),
            DiagnosticSeverity::INFORMATION
        );
        assert_eq!(
            parse_severity(&json!({"diagnostic_severity": "hint"}), key, default),
            DiagnosticSeverity::HINT
        );
        assert_eq!(parse_severity(&json!({}), key, default), DiagnosticSeverity::ERROR);
        assert_eq!(
            parse_severity(&json!({"diagnostic_severity": "garbage"}), key, default),
            DiagnosticSeverity::ERROR
        );
    }

    #[test]
    fn parse_severity_reads_approximation_key_with_its_own_default() {
        use serde_json::json;
        let key = "approximation_severity";
        let default = DiagnosticSeverity::WARNING;
        // Missing/malformed falls back to the *approximation* default
        // (WARNING), independent of the mismatch default (ERROR).
        assert_eq!(parse_severity(&json!({}), key, default), DiagnosticSeverity::WARNING);
        assert_eq!(
            parse_severity(&json!({"approximation_severity": "hint"}), key, default),
            DiagnosticSeverity::HINT
        );
        assert_eq!(
            parse_severity(&json!({"approximation_severity": "error"}), key, default),
            DiagnosticSeverity::ERROR
        );
        // A `diagnostic_severity` key present alongside doesn't leak in.
        assert_eq!(
            parse_severity(
                &json!({"diagnostic_severity": "error", "approximation_severity": "information"}),
                key,
                default
            ),
            DiagnosticSeverity::INFORMATION
        );
    }

    #[test]
    fn shape_error_to_diagnostic_uses_kind_specific_severity() {
        let range = tree_sitter::Range {
            start_point: tree_sitter::Point::new(0, 0),
            end_point: tree_sitter::Point::new(0, 1),
            start_byte: 0,
            end_byte: 1,
        };
        let uri = Url::parse("file:///test.py").unwrap();
        let mismatch = ShapeError::mismatch("x", "bad shape", range);
        let approximation = ShapeError::approximation("y", "approx shape", range);

        let diag = shape_error_to_diagnostic(
            mismatch,
            &uri,
            &lines("x", &LineIndex::new("x")),
            DiagnosticSeverity::ERROR,
            DiagnosticSeverity::WARNING,
        );
        assert_eq!(diag.severity, Some(DiagnosticSeverity::ERROR));

        let diag = shape_error_to_diagnostic(
            approximation,
            &uri,
            &lines("y", &LineIndex::new("y")),
            DiagnosticSeverity::ERROR,
            DiagnosticSeverity::WARNING,
        );
        assert_eq!(diag.severity, Some(DiagnosticSeverity::WARNING));

        let approximation2 = ShapeError::approximation("z", "approx shape", range);
        let diag = shape_error_to_diagnostic(
            approximation2,
            &uri,
            &lines("z", &LineIndex::new("z")),
            DiagnosticSeverity::HINT,
            DiagnosticSeverity::INFORMATION,
        );
        assert_eq!(diag.severity, Some(DiagnosticSeverity::INFORMATION));
    }

    #[test]
    fn shape_error_to_diagnostic_maps_related_information() {
        let text = "x\n  abc";
        let range = tree_sitter::Range {
            start_point: tree_sitter::Point::new(0, 0),
            end_point: tree_sitter::Point::new(0, 1),
            start_byte: 0,
            end_byte: 1,
        };
        let related_range = tree_sitter::Range {
            start_point: tree_sitter::Point::new(1, 2),
            end_point: tree_sitter::Point::new(1, 5),
            start_byte: 4,
            end_byte: 7,
        };
        let uri = Url::parse("file:///test.py").unwrap();
        let error = ShapeError::mismatch("y", "matmul dimension mismatch", range)
            .with_related(related_range, "other operand `b`: shape [n, d]");

        let diag = shape_error_to_diagnostic(
            error,
            &uri,
            &lines(text, &LineIndex::new(text)),
            DiagnosticSeverity::ERROR,
            DiagnosticSeverity::WARNING,
        );

        let related = diag.related_information.expect("related_information");
        assert_eq!(related.len(), 1);
        assert_eq!(related[0].location.uri, uri);
        assert_eq!(related[0].location.range, ts_range_to_lsp_range(text, related_range));
        assert_eq!(related[0].message, "other operand `b`: shape [n, d]");
    }

    #[test]
    fn shape_error_to_diagnostic_no_related_when_absent() {
        let range = tree_sitter::Range {
            start_point: tree_sitter::Point::new(0, 0),
            end_point: tree_sitter::Point::new(0, 1),
            start_byte: 0,
            end_byte: 1,
        };
        let uri = Url::parse("file:///test.py").unwrap();
        let error = ShapeError::mismatch("x", "bad shape", range);
        let diag = shape_error_to_diagnostic(
            error,
            &uri,
            &lines("x", &LineIndex::new("x")),
            DiagnosticSeverity::ERROR,
            DiagnosticSeverity::WARNING,
        );
        assert!(diag.related_information.is_none());
    }

    #[test]
    fn lsp_positions_use_utf16_code_units() {
        let text = "πx\n😀z";
        let ts = tree_sitter::Range {
            start_point: tree_sitter::Point::new(0, 2),
            end_point: tree_sitter::Point::new(1, 5),
            start_byte: 2,
            end_byte: 9,
        };
        let lsp = ts_range_to_lsp_range(text, ts);
        assert_eq!(lsp.start, Position { line: 0, character: 1 });
        assert_eq!(lsp.end, Position { line: 1, character: 3 });
        assert_eq!(lsp_position_to_byte(text, &lsp.start), Some(2));
        assert_eq!(lsp_position_to_byte("😀", &Position { line: 0, character: 1 }), None);
    }

    #[test]
    fn dimension_definition_uses_first_name_in_the_same_scope() {
        let code = r#"def first(x: Float[Array, "n width"], y: Float[Array, "n width"]):
    pass

def second(x: Float[Array, "n width"], y: Float[Array, "n width"]):
    pass"#;
        let analysis = analyze(code);
        let use_byte = code.rfind("n width").unwrap();
        let second_start = code.find("def second").unwrap();
        let position = Position::new(3, (use_byte - second_start) as u32);
        let definition = find_dimension_definition(&analysis.scopes, &lines(code, &LineIndex::new(code)), &position).unwrap();

        assert!(definition.start_byte > second_start);
        assert_eq!(&code[definition.start_byte..definition.end_byte], "n");
    }

    #[test]
    fn dimension_definition_skips_concrete_and_expression_dimensions() {
        let code = r#"def f(x: Float[Array, "3 hidden*2"]):
    pass"#;
        let analysis = analyze(code);
        for token in ["3", "hidden*2"] {
            let byte = code.find(token).unwrap();
            let position = Position::new(0, byte as u32);
            assert!(find_dimension_definition(&analysis.scopes, &lines(code, &LineIndex::new(code)), &position).is_none());
        }
    }

    #[test]
    fn transpose_quick_fix_is_versioned_and_utf16_safe() {
        let code = r#"def f(α: Float[Array, "m k"], b: Float[Array, "n k"]):
    y = α @ b"#;
        let analysis = analyze(code);
        let ndim_lsp::ShapeFix::AppendTranspose { expression_range, .. } =
            analysis.errors[0].fix.as_ref().unwrap();
        let request_range = ts_range_to_lsp_range(code, *expression_range);
        let uri = Url::parse("file:///test.py").unwrap();
        let actions = transpose_quick_fixes(&analysis, &lines(code, &LineIndex::new(code)), &uri, 7, &request_range, None);

        assert_eq!(actions.len(), 1);
        let CodeActionOrCommand::CodeAction(action) = &actions[0] else {
            panic!("expected code action");
        };
        assert_eq!(action.title, "Append .T to the right operand");
        let changes = action.edit.as_ref().unwrap().document_changes.as_ref().unwrap();
        let DocumentChanges::Edits(edits) = changes else {
            panic!("expected versioned edits");
        };
        assert_eq!(edits[0].text_document.version, Some(7));
        let OneOf::Left(edit) = &edits[0].edits[0] else {
            panic!("expected text edit");
        };
        assert_eq!(edit.new_text, ".T");
        assert_eq!(edit.range.start, edit.range.end);
        assert_eq!(lsp_position_to_byte(code, &edit.range.start), code.rfind('b').map(|i| i + 1));

        let filtered = transpose_quick_fixes(
            &analysis,
            &lines(code, &LineIndex::new(code)),
            &uri,
            7,
            &request_range,
            Some(&[CodeActionKind::REFACTOR]),
        );
        assert!(filtered.is_empty());
    }

    fn hover_at(code: &str, needle: &str, nth: usize) -> Option<Vec<String>> {
        let mut parser = Parser::new();
        parser.set_language(&tree_sitter_python::LANGUAGE.into()).unwrap();
        let tree = parser.parse(code, None).unwrap();
        let byte = code.match_indices(needle).nth(nth).expect(needle).0;
        hover_shape(&analyze(code), tree.root_node(), code, byte).map(|(_, _, shape)| shape)
    }

    #[test]
    fn hover_shows_the_shape_that_holds_at_the_cursor() {
        let code = "import torch\n\ndef f(y: Float[Array, \"a b\"], obj):\n    x = torch.zeros(3, 4)\n    z = obj.x + x\n    g(x=y)\n    x = torch.zeros(5)\n    w = x\n    y = y.T\n    u = y\n    x = foo()\n    v = x\n";
        let s = |dims: &[&str]| Some(dims.iter().map(|d| d.to_string()).collect::<Vec<_>>());
        let cases: &[(&str, usize, Option<Vec<String>>)] = &[
            ("x = torch.zeros(3", 0, s(&["3", "4"])),
            ("x + x", 0, None),
            ("x\n    g", 0, s(&["3", "4"])),
            ("x=y", 0, None),
            ("y)\n", 0, s(&["a", "b"])),
            ("x = torch.zeros(5", 0, s(&["5"])),
            ("x\n    y = y.T", 0, s(&["5"])),
            ("y: Float", 0, s(&["a", "b"])),
            ("y.T", 0, s(&["a", "b"])),
            ("y\n    x = foo", 0, s(&["b", "a"])),
            ("x\n", 2, None),
        ];
        for (needle, nth, want) in cases {
            assert_eq!(&hover_at(code, needle, *nth), want, "{needle}");
        }
    }

    #[test]
    fn hover_in_a_loop_with_a_later_binding_is_unknown() {
        let code = "import torch\n\ndef f(w):\n    x = torch.zeros(3, 4)\n    for i in range(2):\n        y = x\n        x = x @ w\n";
        assert_eq!(hover_at(code, "x\n        x =", 0), None);
        assert_eq!(hover_at(code, "x = torch", 0), Some(vec!["3".into(), "4".into()]));
    }

    #[test]
    fn format_hover_basic() {
        assert_eq!(
            format_hover("x", &["batch".into(), "features".into()]),
            "x: Float[Array, \"batch features\"]"
        );
    }

    #[test]
    fn format_hover_single_dim() {
        assert_eq!(
            format_hover("vec", &["n".into()]),
            "vec: Float[Array, \"n\"]"
        );
    }

    #[test]
    fn format_hover_scalar() {
        assert_eq!(format_hover("s", &[]), "s: Scalar");
    }

    #[test]
    fn find_shape_innermost_scope_wins() {
        use ndim_lsp::FunctionShapeScope;
        use std::collections::HashMap;

        let mut outer_shapes: HashMap<String, Vec<String>> = HashMap::new();
        outer_shapes.insert("x".into(), vec!["outer_dim".into()]);

        let mut inner_shapes: HashMap<String, Vec<String>> = HashMap::new();
        inner_shapes.insert("x".into(), vec!["inner_dim".into()]);

        let scopes = vec![
            FunctionShapeScope {
                function_name: None,
                start_byte: 0,
                end_byte: 200,
                shapes: outer_shapes,
                return_shape: None,
                return_items: None,
                tuple_params: HashMap::new(),
                size_params: Vec::new(),
                param_order: Vec::new(),
            all_params: Vec::new(),
            dimension_sites: Vec::new(),
            },
            FunctionShapeScope {
                function_name: Some("foo".into()),
                start_byte: 20,
                end_byte: 180,
                shapes: inner_shapes,
                return_shape: None,
                return_items: None,
                tuple_params: HashMap::new(),
                size_params: Vec::new(),
                param_order: Vec::new(),
            all_params: Vec::new(),
            dimension_sites: Vec::new(),
            },
        ];

        // Cursor at byte 50 falls in both scopes; inner should win
        let result = find_shape_for_variable(&scopes, 50, "x");
        assert_eq!(result, Some(vec!["inner_dim".into()]));
    }

    #[test]
    fn find_shape_falls_back_to_outer() {
        use ndim_lsp::FunctionShapeScope;
        use std::collections::HashMap;

        let mut outer_shapes: HashMap<String, Vec<String>> = HashMap::new();
        outer_shapes.insert("y".into(), vec!["outer".into()]);

        let inner_shapes: HashMap<String, Vec<String>> = HashMap::new();

        let scopes = vec![
            FunctionShapeScope {
                function_name: None,
                start_byte: 0,
                end_byte: 200,
                shapes: outer_shapes,
                return_shape: None,
                return_items: None,
                tuple_params: HashMap::new(),
                size_params: Vec::new(),
                param_order: Vec::new(),
            all_params: Vec::new(),
            dimension_sites: Vec::new(),
            },
            FunctionShapeScope {
                function_name: Some("foo".into()),
                start_byte: 20,
                end_byte: 180,
                shapes: inner_shapes,
                return_shape: None,
                return_items: None,
                tuple_params: HashMap::new(),
                size_params: Vec::new(),
                param_order: Vec::new(),
            all_params: Vec::new(),
            dimension_sites: Vec::new(),
            },
        ];

        // "y" is only in the outer scope
        let result = find_shape_for_variable(&scopes, 50, "y");
        assert_eq!(result, Some(vec!["outer".into()]));
    }

    #[test]
    fn find_shape_not_found() {
        use ndim_lsp::FunctionShapeScope;
        use std::collections::HashMap;

        let scopes = vec![FunctionShapeScope {
            function_name: None,
            start_byte: 0,
            end_byte: 100,
            shapes: HashMap::new(),
            return_shape: None,
            return_items: None,
            tuple_params: HashMap::new(),
            size_params: Vec::new(),
            param_order: Vec::new(),
        all_params: Vec::new(),
            dimension_sites: Vec::new(),
        }];

        let result = find_shape_for_variable(&scopes, 50, "z");
        assert_eq!(result, None);
    }

    /// Drop guard that saves an environment variable's value and restores it
    /// on drop, so env-mutating subcases inside a single test don't leak state.
    struct EnvGuard {
        var: &'static str,
        prev: Option<String>,
    }
    impl EnvGuard {
        fn save_and_clear(var: &'static str) -> Self {
            let prev = std::env::var(var).ok();
            if prev.is_some() {
                unsafe {
                    std::env::remove_var(var);
                }
            }
            Self { var, prev }
        }
    }
    impl Drop for EnvGuard {
        fn drop(&mut self) {
            unsafe {
                match &self.prev {
                    Some(v) => std::env::set_var(self.var, v),
                    None => std::env::remove_var(self.var),
                }
            }
        }
    }

    fn make_site_packages(base: &std::path::Path, py_dir: &str) -> PathBuf {
        let site = base.join("lib").join(py_dir).join("site-packages");
        std::fs::create_dir_all(&site).unwrap();
        site
    }

    fn make_win_site_packages(base: &std::path::Path) -> PathBuf {
        let site = base.join("Lib").join("site-packages");
        std::fs::create_dir_all(&site).unwrap();
        site
    }

    /// All discovery cases bundled into a single `#[test]` so they
    /// run sequentially — they share global env-var state, which would
    /// otherwise race under cargo's parallel test runner. EnvGuard restores
    /// any prior `VIRTUAL_ENV` / `CONDA_PREFIX` even on panic.
    #[test]
    fn python_site_packages_discovery_cases() {
        // Save and clear both env vars for a known baseline.
        let _ve = EnvGuard::save_and_clear("VIRTUAL_ENV");
        let _ce = EnvGuard::save_and_clear("CONDA_PREFIX");

        // Case: empty workspace, no env vars -> empty.
        {
            let tmp = tempfile::tempdir().unwrap();
            let roots = vec![tmp.path().to_path_buf()];
            assert!(python_site_packages_roots(&roots).is_empty());
        }

        // Case: workspace contains .venv/lib/python3.11/site-packages.
        {
            let tmp = tempfile::tempdir().unwrap();
            let site = make_site_packages(&tmp.path().join(".venv"), "python3.11");
            let roots = vec![tmp.path().to_path_buf()];
            let got = python_site_packages_roots(&roots);
            assert_eq!(got.len(), 1);
            assert_eq!(
                std::fs::canonicalize(&got[0]).unwrap(),
                std::fs::canonicalize(&site).unwrap()
            );
        }

        // Case: workspace contains venv/lib/python3.12/site-packages.
        {
            let tmp = tempfile::tempdir().unwrap();
            let site = make_site_packages(&tmp.path().join("venv"), "python3.12");
            let roots = vec![tmp.path().to_path_buf()];
            let got = python_site_packages_roots(&roots);
            assert_eq!(got.len(), 1);
            assert_eq!(
                std::fs::canonicalize(&got[0]).unwrap(),
                std::fs::canonicalize(&site).unwrap()
            );
        }

        // Case: workspace contains .venv/Lib/site-packages (Windows-style).
        {
            let tmp = tempfile::tempdir().unwrap();
            let site = make_win_site_packages(&tmp.path().join(".venv"));
            let roots = vec![tmp.path().to_path_buf()];
            let got = python_site_packages_roots(&roots);
            assert_eq!(got.len(), 1);
            assert_eq!(
                std::fs::canonicalize(&got[0]).unwrap(),
                std::fs::canonicalize(&site).unwrap()
            );
        }

        // Case: VIRTUAL_ENV points at a tempdir with lib/python3.12/site-packages.
        {
            let tmp = tempfile::tempdir().unwrap();
            let site = make_site_packages(tmp.path(), "python3.12");
            unsafe {
                std::env::set_var("VIRTUAL_ENV", tmp.path());
            }
            let got = python_site_packages_roots(&[]);
            unsafe {
                std::env::remove_var("VIRTUAL_ENV");
            }
            assert_eq!(got.len(), 1);
            assert_eq!(
                std::fs::canonicalize(&got[0]).unwrap(),
                std::fs::canonicalize(&site).unwrap()
            );
        }

        // Case: CONDA_PREFIX points at a tempdir with lib/python3.10/site-packages.
        {
            let tmp = tempfile::tempdir().unwrap();
            let site = make_site_packages(tmp.path(), "python3.10");
            unsafe {
                std::env::set_var("CONDA_PREFIX", tmp.path());
            }
            let got = python_site_packages_roots(&[]);
            unsafe {
                std::env::remove_var("CONDA_PREFIX");
            }
            assert_eq!(got.len(), 1);
            assert_eq!(
                std::fs::canonicalize(&got[0]).unwrap(),
                std::fs::canonicalize(&site).unwrap()
            );
        }

        // Case: VIRTUAL_ENV set AND workspace has .venv (different paths) ->
        // both returned, no duplicates.
        {
            let venv_tmp = tempfile::tempdir().unwrap();
            let ws_tmp = tempfile::tempdir().unwrap();
            let venv_site = make_site_packages(venv_tmp.path(), "python3.11");
            let ws_site = make_site_packages(&ws_tmp.path().join(".venv"), "python3.11");
            unsafe {
                std::env::set_var("VIRTUAL_ENV", venv_tmp.path());
            }
            let got = python_site_packages_roots(&[ws_tmp.path().to_path_buf()]);
            unsafe {
                std::env::remove_var("VIRTUAL_ENV");
            }
            assert_eq!(got.len(), 2);
            let canon: HashSet<PathBuf> = got
                .iter()
                .map(|p| std::fs::canonicalize(p).unwrap())
                .collect();
            assert!(canon.contains(&std::fs::canonicalize(&venv_site).unwrap()));
            assert!(canon.contains(&std::fs::canonicalize(&ws_site).unwrap()));
        }

        // Case: nonexistent candidate paths are filtered (workspace has no
        // .venv or venv -> empty).
        {
            let tmp = tempfile::tempdir().unwrap();
            let roots = vec![tmp.path().to_path_buf()];
            assert!(python_site_packages_roots(&roots).is_empty());
        }

        // Case: symlinked .venv -> a real venv dir; both candidate paths
        // would otherwise appear, but they canonicalize to the same target.
        #[cfg(unix)]
        {
            let real_tmp = tempfile::tempdir().unwrap();
            let real_site = make_site_packages(real_tmp.path(), "python3.11");

            let ws_tmp = tempfile::tempdir().unwrap();
            // Make ws/.venv a symlink to real_tmp.
            std::os::unix::fs::symlink(real_tmp.path(), ws_tmp.path().join(".venv")).unwrap();

            unsafe {
                std::env::set_var("VIRTUAL_ENV", real_tmp.path());
            }
            let got = python_site_packages_roots(&[ws_tmp.path().to_path_buf()]);
            unsafe {
                std::env::remove_var("VIRTUAL_ENV");
            }
            // Both probes find real_site (once directly, once via symlink),
            // but canonicalization should collapse them to one entry.
            assert_eq!(
                got.len(),
                1,
                "expected symlinked .venv to be deduped against VIRTUAL_ENV target, got {:?}",
                got
            );
            assert_eq!(
                std::fs::canonicalize(&got[0]).unwrap(),
                std::fs::canonicalize(&real_site).unwrap()
            );
        }
    }

    #[test]
    fn position_to_byte_via_tree_sitter() {
        // Verify that converting an LSP Position through tree-sitter's
        // descendant_for_point_range gives the correct byte offset.
        let text = "hello\nworld\n";
        let mut parser = Parser::new();
        parser
            .set_language(&tree_sitter_python::LANGUAGE.into())
            .unwrap();
        let tree = parser.parse(text, None).unwrap();
        let root = tree.root_node();

        // Point at line 1, column 0 should land on 'w' which is byte 6
        let point = tree_sitter::Point::new(1, 0);
        let node = root.descendant_for_point_range(point, point).unwrap();
        // The node should start at byte 6 (after "hello\n")
        assert_eq!(node.start_byte(), 6);
    }

    #[test]
    fn line_length_basic() {
        let text = "x = 1\ny = 2\n";
        let lens = line_lengths_in_range(text, 0, 1);
        assert_eq!(lens.get(&0).copied(), Some(5));
        assert_eq!(lens.get(&1).copied(), Some(5));
    }

    #[test]
    fn line_length_utf16() {
        // α is U+03B1 → 2 UTF-16 code units. "α = 1" → 2+3 = 5 code units, but 5+2=7 bytes.
        let text = "\u{03b1} = 1\n";
        let lens = line_lengths_in_range(text, 0, 0);
        assert_eq!(lens.get(&0).copied(), Some(5)); // UTF-16 code units, not bytes
        assert_ne!(
            lens[&0] as usize,
            text.lines().next().unwrap().len()
        ); // bytes ≠ code units
    }

    #[test]
    fn line_length_empty_line() {
        let text = "\n\n";
        let lens = line_lengths_in_range(text, 0, 1);
        assert_eq!(lens.get(&0).copied(), Some(0));
        assert_eq!(lens.get(&1).copied(), Some(0));
    }

    #[test]
    fn line_length_out_of_range() {
        let text = "abc\n";
        // Lines past the end of the text are absent; callers default to 0.
        assert_eq!(line_lengths_in_range(text, 99, 120).get(&99), None);
    }

    #[test]
    fn line_length_window_excludes_outside_lines() {
        let text = "a\nbb\nccc\ndddd\n";
        let lens = line_lengths_in_range(text, 1, 2);
        assert_eq!(lens.get(&0), None);
        assert_eq!(lens.get(&1).copied(), Some(2));
        assert_eq!(lens.get(&2).copied(), Some(3));
        assert_eq!(lens.get(&3), None);
    }

    fn cached(text: &str, rev: u64) -> CachedAnalysis {
        let mut parser = Parser::new();
        parser
            .set_language(&tree_sitter_python::LANGUAGE.into())
            .unwrap();
        CachedAnalysis {
            analysis: Arc::new(analyze(text)),
            text: Arc::from(text),
            tree: Arc::new(parser.parse(text, None).unwrap()),
            lines: Arc::new(LineIndex::new(text)),
            memo: Arc::default(),
            reads: Arc::default(),
            version: 1,
            rev,
        }
    }

    #[test]
    fn incremental_compute_equals_fresh_compute() {
        let cache = new_resolution_cache();
        let old = "import jax.numpy as jnp\n\ndef f(x):\n    y = jnp.zeros((3, 4))\n    return y\n";
        let new = "import jax.numpy as jnp\n\ndef f(x):\n    y = jnp.zeros((3, 5))\n    z = y.T\n    return z\n";
        let base = cached(old, 0);
        let inc = compute_analysis(new, Some(&base), &[], &cache, &Buffers::new()).unwrap();
        let fresh = compute_analysis(new, None, &[], &cache, &Buffers::new()).unwrap();
        assert_eq!(inc.analysis, fresh.analysis);
        assert!(first_tree_difference(&inc.tree, &fresh.tree).is_none());
        assert!(inc.mismatch.is_none());
    }

    #[test]
    fn memoized_compute_equals_fresh_compute_along_edits() {
        let cache = new_resolution_cache();
        let texts = [
            "import jax.numpy as jnp\n\ndef f(x):\n    y = jnp.zeros((3, 4))\n    return y\n\ndef g(x):\n    z = jnp.ones((2, 2))\n    return z\n",
            "import jax.numpy as jnp\n\ndef f(x):\n    y = jnp.zeros((3, 5))\n    return y\n\ndef g(x):\n    z = jnp.ones((2, 2))\n    return z\n",
            "import jax.numpy as jnp\n\ndef g(x):\n    z = jnp.ones((2, 2))\n    return z\n\ndef f(x):\n    y = jnp.zeros((3, 5))\n    return y\n",
        ];
        let mut base: Option<CachedAnalysis> = None;
        let mut hits = Vec::new();
        for text in texts {
            // Verified: a difference from the fresh analysis panics.
            let run = analyze_text(text, base.as_ref(), &[], &cache, &Buffers::new(), true).unwrap();
            let fresh = compute_analysis(text, None, &[], &cache, &Buffers::new()).unwrap();
            assert_eq!(run.analysis, fresh.analysis);
            assert!(run.mismatch.is_none());
            hits.push(run.memo.stats().syntax_hits);
            base = Some(CachedAnalysis {
                analysis: Arc::new(run.analysis),
                text: Arc::from(text),
                tree: Arc::new(run.tree),
                lines: Arc::new(run.lines),
                memo: Arc::new(run.memo),
                reads: Arc::new(run.reads),
                version: 1,
                rev: 0,
            });
        }
        // The first text builds no memo, the second builds it, and the third
        // reuses both functions and the import, which only moved.
        assert_eq!(hits, [0, 0, 3]);
    }

    #[tokio::test]
    async fn only_a_result_for_the_newest_text_commits_state() {
        let mut backend = None;
        let (_service, _socket) = LspService::new(|client| {
            let b = new_backend(client);
            backend = Some(b.clone());
            b
        });
        let backend = backend.unwrap();
        let uri = Url::parse("file:///a.py").unwrap();

        let old_rev = backend.set_document(&uri, "x = 1\n".into(), 1, Duration::ZERO, true);
        let new_rev = backend.set_document(&uri, "x = 2\n".into(), 2, Duration::ZERO, true);

        let committed = |b: &Backend| b.documents.read().unwrap().get(&uri)?.committed.clone();
        backend.commit(&uri, &cached("x = 1\n", old_rev.unwrap()));
        assert!(committed(&backend).is_none());

        backend.commit(&uri, &cached("x = 2\n", new_rev.unwrap()));
        assert_eq!(&*committed(&backend).unwrap().text, "x = 2\n");

        backend
            .did_close(DidCloseTextDocumentParams {
                text_document: tower_lsp::lsp_types::TextDocumentIdentifier { uri: uri.clone() },
            })
            .await;
        assert!(backend.documents.read().unwrap().is_empty());
        backend.commit(&uri, &cached("x = 2\n", new_rev.unwrap()));
        assert!(backend.documents.read().unwrap().is_empty());
    }
}
