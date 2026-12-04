import AppKit

final class StyledButton: NSButton {
    var normalBg: NSColor = .white { didSet { refreshColors() } }
    var normalFg: NSColor = NSColor(calibratedRed: 0.059, green: 0.090, blue: 0.165, alpha: 1) { didSet { refreshColors() } }
    var borderCol: NSColor = NSColor(calibratedRed: 0.859, green: 0.894, blue: 0.933, alpha: 1) { didSet { refreshColors() } }
    var cornerRad: CGFloat = 8 { didSet { layer?.cornerRadius = cornerRad } }
    var buttonFont: NSFont = .systemFont(ofSize: 12.5, weight: .semibold) { didSet { refreshColors() } }

    override var isEnabled: Bool {
        didSet { refreshColors() }
    }

    override var title: String {
        didSet { refreshColors() }
    }

    convenience init(title: String) {
        self.init(frame: .zero)
        self.title = title
        isBordered = false
        wantsLayer = true
        setButtonType(.momentaryPushIn)
        refreshColors()
    }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        refreshColors()
    }

    func refreshColors() {
        wantsLayer = true
        layer?.cornerRadius = cornerRad
        layer?.borderWidth = 1
        let alpha: CGFloat = isEnabled ? 1.0 : 0.48
        layer?.backgroundColor = normalBg.withAlphaComponent(alpha).cgColor
        layer?.borderColor = borderCol.withAlphaComponent(alpha).cgColor
        let p = NSMutableParagraphStyle()
        p.alignment = .center
        attributedTitle = NSAttributedString(
            string: title,
            attributes: [
                .font: buttonFont,
                .foregroundColor: normalFg.withAlphaComponent(alpha),
                .paragraphStyle: p,
            ]
        )
    }
}

private final class CardBox: NSView {
    init() {
        super.init(frame: .zero)
        wantsLayer = true
        layer?.backgroundColor = NSColor.white.cgColor
        layer?.borderColor = NSColor(calibratedRed: 0.886, green: 0.918, blue: 0.949, alpha: 1).cgColor
        layer?.borderWidth = 1
        layer?.cornerRadius = 10
    }

    required init?(coder: NSCoder) { fatalError() }
}

final class ControlWindowController: NSWindowController, NSWindowDelegate, NSTextViewDelegate, NSComboBoxDelegate, NSTextFieldDelegate {
    var onTranslate: (() -> Void)?
    var onToggleLive: (() -> Void)?
    var onPickRegion: (() -> Void)?
    var onClearRegion: (() -> Void)?
    var onToggleHideOverlay: (() -> Void)?
    var onClearOverlay: (() -> Void)?
    var onResetHistory: (() -> Void)?
    var onSettingsChanged: ((ShiokazeSettings, _ contextChanged: Bool) -> Void)?
    var onFetchModels: ((_ baseUrl: String, _ apiKey: String) -> Void)?

    private var settings: ShiokazeSettings
    private let fontName: String
    private var suppressCallbacks = false
    private var keyVisible = false
    private var compactMode = false
    private var contextDebounceTimer: Timer?

    private let rootStack = NSStackView()
    private let setupStack = NSStackView()

    private let snapshotBtn = StyledButton(title: "Translate Screen  ⌃⌥Q")
    private let liveBtn = StyledButton(title: "Live Watch  ⌃⌥L")
    private let compactBtn = StyledButton(title: "Compact")

    private let regionChip = NSTextField(labelWithString: "Area: Full Screen")
    private let pickRegionBtn = StyledButton(title: "Region  ⌃⌥R")
    private let fullBtn = StyledButton(title: "Full")

    private let hideBtn = StyledButton(title: "Hide  ⌃⌥H")
    private let clearBtn = StyledButton(title: "Clear")
    private let resetHistoryBtn = StyledButton(title: "Reset History")

    private let contextTextView = NSTextView()
    private let providerPopup = NSPopUpButton(frame: .zero, pullsDown: false)
    private let modelCombo = NSComboBox()

    private let serverLabel = NSTextField(labelWithString: "Server URL")
    private let serverRow = NSStackView()
    private let serverUrlField = NSTextField()
    private let fetchBtn = StyledButton(title: "Fetch")

    private let keyLabel = NSTextField(labelWithString: "API key")
    private let secureKeyField = NSSecureTextField()
    private let plainKeyField = NSTextField()
    private let toggleKeyBtn = StyledButton(title: "Show")

    private let thinkingCheck = NSButton(checkboxWithTitle: "Thinking", target: nil, action: nil)
    private let effortPopup = NSPopUpButton(frame: .zero, pullsDown: false)
    private let tempCheck = NSButton(checkboxWithTitle: "Temp", target: nil, action: nil)
    private let tempField = NSTextField()
    private let tempStepper = NSStepper()

    private let alwaysOnTopCheck = NSButton(checkboxWithTitle: "Always on top", target: nil, action: nil)
    private let hideHoverCheck = NSButton(checkboxWithTitle: "Hide on hover", target: nil, action: nil)
    private let splitSpreadCheck = NSButton(checkboxWithTitle: "Split 2-page", target: nil, action: nil)
    private let hideCaptureCheck = NSButton(checkboxWithTitle: "Hide from capture", target: nil, action: nil)

    private let statusDot = NSView()
    private let statusLabel = NSTextField(wrappingLabelWithString: "Loading MLX & CoreML models...")

    init(settings: ShiokazeSettings, fontName: String) {
        self.settings = settings
        self.fontName = fontName

        let win = NSWindow(
            contentRect: NSRect(x: 80, y: 200, width: 468, height: 640),
            styleMask: [.titled, .closable, .miniaturizable],
            backing: .buffered,
            defer: false
        )
        win.title = "Shiokaze v0.6.1 Native"
        win.appearance = NSAppearance(named: .aqua)
        win.backgroundColor = NSColor(calibratedRed: 0.969, green: 0.980, blue: 0.992, alpha: 1)
        win.isReleasedWhenClosed = false

        super.init(window: win)
        win.delegate = self

        buildUI()
        syncUIFromSettings()
        applyWindowBehavior()
        fitWindowHeight()
    }

    required init?(coder: NSCoder) { fatalError() }

    func showAndFocus() {
        showWindow(nil)
        window?.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        applyWindowBehavior()
        fitWindowHeight()
    }

    func updateSettings(_ newSettings: ShiokazeSettings) {
        settings = newSettings
        syncUIFromSettings()
        applyWindowBehavior()
    }

    func setStatus(_ text: String) {
        statusLabel.stringValue = text
        let lower = text.lowercased()
        let dotColor: NSColor
        let textColor: NSColor
        if lower.hasPrefix("error:") || lower.contains("error") || lower.contains("disabled") {
            dotColor = NSColor(calibratedRed: 0.863, green: 0.149, blue: 0.149, alpha: 1)
            textColor = NSColor(calibratedRed: 0.725, green: 0.110, blue: 0.110, alpha: 1)
        } else if lower.contains("live") || lower.contains("cache") {
            dotColor = NSColor(calibratedRed: 0.051, green: 0.580, blue: 0.533, alpha: 1)
            textColor = NSColor(calibratedRed: 0.200, green: 0.255, blue: 0.333, alpha: 1)
        } else {
            dotColor = NSColor(calibratedRed: 0.055, green: 0.647, blue: 0.914, alpha: 1)
            textColor = NSColor(calibratedRed: 0.200, green: 0.255, blue: 0.333, alpha: 1)
        }
        statusDot.layer?.backgroundColor = dotColor.cgColor
        statusLabel.textColor = textColor
        fitWindowHeight()
    }

    func setBusy(_ busy: Bool) {
        snapshotBtn.isEnabled = !busy
        snapshotBtn.title = busy ? "Translating..." : "Translate Screen  ⌃⌥Q"
    }

    func setLiveActive(_ active: Bool) {
        if active {
            liveBtn.normalBg = NSColor(calibratedRed: 0.051, green: 0.580, blue: 0.533, alpha: 1)
            liveBtn.normalFg = .white
            liveBtn.borderCol = NSColor(calibratedRed: 0.059, green: 0.463, blue: 0.431, alpha: 1)
            liveBtn.title = "Live Watch: On  ⌃⌥L"
        } else {
            liveBtn.normalBg = .white
            liveBtn.normalFg = NSColor(calibratedRed: 0.059, green: 0.090, blue: 0.165, alpha: 1)
            liveBtn.borderCol = NSColor(calibratedRed: 0.859, green: 0.894, blue: 0.933, alpha: 1)
            liveBtn.title = "Live Watch  ⌃⌥L"
        }
    }

    func setOverlayHidden(_ hidden: Bool) {
        hideBtn.title = hidden ? "Show  ⌃⌥H" : "Hide  ⌃⌥H"
    }

    func setHistoryCount(_ count: Int) {
        resetHistoryBtn.title = count > 0 ? "Reset History (\(count))" : "Reset History"
        resetHistoryBtn.isEnabled = count > 0
    }

    func setLlamaCppFetchLoading(_ loading: Bool) {
        fetchBtn.isEnabled = !loading
        fetchBtn.title = loading ? "Fetching..." : "Fetch"
    }

    func applyFetchedModels(_ models: [String], userInitiated: Bool, url: String) {
        setLlamaCppFetchLoading(false)
        guard selectedProvider() == "llamacpp" else { return }
        if models.isEmpty {
            if userInitiated {
                setStatus("Error: Could not fetch models from \(url)/v1/models.")
            }
            return
        }
        suppressCallbacks = true
        let current = modelCombo.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
        modelCombo.removeAllItems()
        modelCombo.addItems(withObjectValues: models + ["auto"])
        if !current.isEmpty && current.lowercased() != "auto" {
            modelCombo.stringValue = current
        } else {
            modelCombo.stringValue = models[0]
            settings.llamacpp_model = models[0]
            suppressCallbacks = false
            onSettingsChanged?(settings, false)
            if userInitiated {
                setStatus("Loaded \(models.count) model(s) from llama.cpp.")
            }
            return
        }
        suppressCallbacks = false
        if userInitiated {
            setStatus("Loaded \(models.count) model(s) from llama.cpp.")
        }
    }

    private func buildUI() {
        guard let contentView = window?.contentView else { return }

        rootStack.orientation = .vertical
        rootStack.alignment = .leading
        rootStack.spacing = 10
        rootStack.edgeInsets = NSEdgeInsets(top: 14, left: 14, bottom: 14, right: 14)
        rootStack.translatesAutoresizingMaskIntoConstraints = false
        contentView.addSubview(rootStack)

        NSLayoutConstraint.activate([
            rootStack.topAnchor.constraint(equalTo: contentView.topAnchor),
            rootStack.leadingAnchor.constraint(equalTo: contentView.leadingAnchor),
            rootStack.trailingAnchor.constraint(equalTo: contentView.trailingAnchor),
            rootStack.widthAnchor.constraint(equalToConstant: 468),
        ])

        // 1. Header
        let header = NSStackView()
        header.orientation = .horizontal
        header.alignment = .centerY
        header.spacing = 8

        let badgeView = NSImageView(image: AppIcon.makeBadgeIcon(size: 26))
        badgeView.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            badgeView.widthAnchor.constraint(equalToConstant: 26),
            badgeView.heightAnchor.constraint(equalToConstant: 26),
        ])

        let titleLbl = NSTextField(labelWithString: "Shiokaze")
        titleLbl.font = .systemFont(ofSize: 16, weight: .bold)
        titleLbl.textColor = NSColor(calibratedRed: 0.059, green: 0.090, blue: 0.165, alpha: 1)

        let kanjiLbl = NSTextField(labelWithString: "潮風")
        kanjiLbl.font = .systemFont(ofSize: 13, weight: .medium)
        kanjiLbl.textColor = NSColor(calibratedRed: 0.392, green: 0.455, blue: 0.545, alpha: 1)

        let verLbl = NSTextField(labelWithString: "  v0.6.1 Native  ")
        verLbl.font = .systemFont(ofSize: 11, weight: .semibold)
        verLbl.textColor = NSColor(calibratedRed: 0.012, green: 0.412, blue: 0.631, alpha: 1)
        verLbl.wantsLayer = true
        verLbl.layer?.backgroundColor = NSColor(calibratedRed: 0.878, green: 0.949, blue: 0.996, alpha: 1).cgColor
        verLbl.layer?.borderColor = NSColor(calibratedRed: 0.729, green: 0.902, blue: 0.992, alpha: 1).cgColor
        verLbl.layer?.borderWidth = 1
        verLbl.layer?.cornerRadius = 9

        let spacer = NSView()
        spacer.setContentHuggingPriority(.defaultLow, for: .horizontal)

        compactBtn.target = self
        compactBtn.action = #selector(toggleCompact)
        compactBtn.heightAnchor.constraint(equalToConstant: 28).isActive = true
        compactBtn.widthAnchor.constraint(equalToConstant: 74).isActive = true

        header.addArrangedSubview(badgeView)
        header.addArrangedSubview(titleLbl)
        header.addArrangedSubview(kanjiLbl)
        header.addArrangedSubview(verLbl)
        header.addArrangedSubview(spacer)
        header.addArrangedSubview(compactBtn)
        addFullWidth(header, to: rootStack)

        // 2. Primary actions
        let actions = NSStackView()
        actions.orientation = .horizontal
        actions.distribution = .fillEqually
        actions.spacing = 8

        snapshotBtn.normalBg = NSColor(calibratedRed: 0.055, green: 0.647, blue: 0.914, alpha: 1)
        snapshotBtn.normalFg = .white
        snapshotBtn.borderCol = NSColor(calibratedRed: 0.008, green: 0.518, blue: 0.780, alpha: 1)
        snapshotBtn.heightAnchor.constraint(equalToConstant: 34).isActive = true
        snapshotBtn.target = self
        snapshotBtn.action = #selector(didTapTranslate)

        liveBtn.heightAnchor.constraint(equalToConstant: 34).isActive = true
        liveBtn.target = self
        liveBtn.action = #selector(didTapLive)

        actions.addArrangedSubview(snapshotBtn)
        actions.addArrangedSubview(liveBtn)
        addFullWidth(actions, to: rootStack)

        // 3. Region utility strip
        let utilRow = NSStackView()
        utilRow.orientation = .horizontal
        utilRow.spacing = 6

        regionChip.font = .systemFont(ofSize: 12, weight: .medium)
        regionChip.textColor = NSColor(calibratedRed: 0.200, green: 0.255, blue: 0.333, alpha: 1)
        regionChip.wantsLayer = true
        regionChip.layer?.backgroundColor = NSColor(calibratedRed: 0.945, green: 0.961, blue: 0.976, alpha: 1).cgColor
        regionChip.layer?.borderColor = NSColor(calibratedRed: 0.886, green: 0.910, blue: 0.941, alpha: 1).cgColor
        regionChip.layer?.borderWidth = 1
        regionChip.layer?.cornerRadius = 7
        regionChip.setContentHuggingPriority(.defaultLow, for: .horizontal)
        regionChip.heightAnchor.constraint(equalToConstant: 28).isActive = true

        pickRegionBtn.target = self
        pickRegionBtn.action = #selector(didTapPickRegion)
        pickRegionBtn.widthAnchor.constraint(equalToConstant: 108).isActive = true
        pickRegionBtn.heightAnchor.constraint(equalToConstant: 28).isActive = true

        fullBtn.target = self
        fullBtn.action = #selector(didTapFullScreen)
        fullBtn.widthAnchor.constraint(equalToConstant: 56).isActive = true
        fullBtn.heightAnchor.constraint(equalToConstant: 28).isActive = true

        utilRow.addArrangedSubview(regionChip)
        utilRow.addArrangedSubview(pickRegionBtn)
        utilRow.addArrangedSubview(fullBtn)
        addFullWidth(utilRow, to: rootStack)

        // 4. Overlay & History strip
        let overlayRow = NSStackView()
        overlayRow.orientation = .horizontal
        overlayRow.distribution = .fillEqually
        overlayRow.spacing = 6

        hideBtn.target = self
        hideBtn.action = #selector(didTapHideOverlay)
        hideBtn.heightAnchor.constraint(equalToConstant: 28).isActive = true

        clearBtn.target = self
        clearBtn.action = #selector(didTapClearOverlay)
        clearBtn.heightAnchor.constraint(equalToConstant: 28).isActive = true

        resetHistoryBtn.target = self
        resetHistoryBtn.action = #selector(didTapResetHistory)
        resetHistoryBtn.heightAnchor.constraint(equalToConstant: 28).isActive = true
        setHistoryCount(0)

        overlayRow.addArrangedSubview(hideBtn)
        overlayRow.addArrangedSubview(clearBtn)
        overlayRow.addArrangedSubview(resetHistoryBtn)
        addFullWidth(overlayRow, to: rootStack)

        // 5. Setup container (collapsible)
        setupStack.orientation = .vertical
        setupStack.alignment = .leading
        setupStack.spacing = 10

        // Context card
        let ctxCard = CardBox()
        let ctxInner = NSStackView()
        ctxInner.orientation = .vertical
        ctxInner.alignment = .leading
        ctxInner.spacing = 6
        ctxInner.edgeInsets = NSEdgeInsets(top: 10, left: 12, bottom: 10, right: 12)
        pinInside(ctxInner, parent: ctxCard)

        let ctxHead = NSStackView()
        ctxHead.orientation = .horizontal
        let ctxTitle = makeFieldLabel("Translation context & pronouns")
        let ctxHint = NSTextField(labelWithString: "Names, gender, honorifics")
        ctxHint.font = .systemFont(ofSize: 11)
        ctxHint.textColor = NSColor(calibratedRed: 0.392, green: 0.455, blue: 0.545, alpha: 1)
        let ctxSp = NSView()
        ctxSp.setContentHuggingPriority(.defaultLow, for: .horizontal)
        ctxHead.addArrangedSubview(ctxTitle)
        ctxHead.addArrangedSubview(ctxSp)
        ctxHead.addArrangedSubview(ctxHint)
        addFullWidth(ctxHead, to: ctxInner)

        let scroll = NSScrollView()
        scroll.hasVerticalScroller = true
        scroll.borderType = .bezelBorder
        scroll.translatesAutoresizingMaskIntoConstraints = false
        scroll.heightAnchor.constraint(equalToConstant: 60).isActive = true

        contextTextView.font = .systemFont(ofSize: 12.5)
        contextTextView.isRichText = false
        contextTextView.delegate = self
        contextTextView.autoresizingMask = [.width]
        scroll.documentView = contextTextView
        addFullWidth(scroll, to: ctxInner)
        addFullWidth(ctxCard, to: setupStack)

        // Engine card
        let engCard = CardBox()
        let engInner = NSStackView()
        engInner.orientation = .vertical
        engInner.alignment = .leading
        engInner.spacing = 8
        engInner.edgeInsets = NSEdgeInsets(top: 10, left: 12, bottom: 10, right: 12)
        pinInside(engInner, parent: engCard)

        // Provider + Model labels
        let pmLabels = NSStackView()
        pmLabels.orientation = .horizontal
        pmLabels.spacing = 8
        let lblProv = makeFieldLabel("Translator")
        lblProv.widthAnchor.constraint(equalToConstant: 158).isActive = true
        let lblMod = makeFieldLabel("Model")
        pmLabels.addArrangedSubview(lblProv)
        pmLabels.addArrangedSubview(lblMod)
        addFullWidth(pmLabels, to: engInner)

        // Provider + Model controls
        let pmRow = NSStackView()
        pmRow.orientation = .horizontal
        pmRow.spacing = 8

        providerPopup.addItems(withTitles: [
            "Claude (Anthropic)",
            "Gemini (Google)",
            "llama.cpp (Server)",
        ])
        providerPopup.target = self
        providerPopup.action = #selector(providerChanged)
        providerPopup.widthAnchor.constraint(equalToConstant: 158).isActive = true

        modelCombo.usesDataSource = false
        modelCombo.isEditable = true
        modelCombo.delegate = self
        modelCombo.target = self
        modelCombo.action = #selector(modelChanged)

        pmRow.addArrangedSubview(providerPopup)
        pmRow.addArrangedSubview(modelCombo)
        addFullWidth(pmRow, to: engInner)

        // llama.cpp Server URL
        serverLabel.font = .systemFont(ofSize: 12, weight: .semibold)
        serverLabel.textColor = NSColor(calibratedRed: 0.278, green: 0.333, blue: 0.412, alpha: 1)
        engInner.addArrangedSubview(serverLabel)

        serverRow.orientation = .horizontal
        serverRow.spacing = 6
        serverUrlField.placeholderString = DEFAULT_LLAMACPP_BASE_URL
        serverUrlField.delegate = self
        serverUrlField.target = self
        serverUrlField.action = #selector(serverUrlEdited)

        fetchBtn.target = self
        fetchBtn.action = #selector(didTapFetchModels)
        fetchBtn.widthAnchor.constraint(equalToConstant: 78).isActive = true
        fetchBtn.heightAnchor.constraint(equalToConstant: 24).isActive = true

        serverRow.addArrangedSubview(serverUrlField)
        serverRow.addArrangedSubview(fetchBtn)
        addFullWidth(serverRow, to: engInner)

        // API key
        keyLabel.font = .systemFont(ofSize: 12, weight: .semibold)
        keyLabel.textColor = NSColor(calibratedRed: 0.278, green: 0.333, blue: 0.412, alpha: 1)
        engInner.addArrangedSubview(keyLabel)

        let keyRow = NSStackView()
        keyRow.orientation = .horizontal
        keyRow.spacing = 6
        secureKeyField.delegate = self
        plainKeyField.delegate = self
        plainKeyField.isHidden = true

        toggleKeyBtn.target = self
        toggleKeyBtn.action = #selector(toggleKeyVisibility)
        toggleKeyBtn.widthAnchor.constraint(equalToConstant: 58).isActive = true
        toggleKeyBtn.heightAnchor.constraint(equalToConstant: 24).isActive = true

        keyRow.addArrangedSubview(secureKeyField)
        keyRow.addArrangedSubview(plainKeyField)
        keyRow.addArrangedSubview(toggleKeyBtn)
        addFullWidth(keyRow, to: engInner)

        // Thinking + Temp row
        let paramRow = NSStackView()
        paramRow.orientation = .horizontal
        paramRow.alignment = .centerY
        paramRow.spacing = 8

        thinkingCheck.target = self
        thinkingCheck.action = #selector(paramControlChanged)
        for item in THINKING_EFFORTS {
            effortPopup.addItem(withTitle: item.label)
        }
        effortPopup.target = self
        effortPopup.action = #selector(paramControlChanged)

        tempCheck.target = self
        tempCheck.action = #selector(paramControlChanged)
        tempField.widthAnchor.constraint(equalToConstant: 52).isActive = true
        tempField.alignment = .right
        tempField.delegate = self
        tempStepper.minValue = 0.0
        tempStepper.maxValue = 2.0
        tempStepper.increment = 0.05
        tempStepper.target = self
        tempStepper.action = #selector(tempStepperChanged)

        let paramSp = NSView()
        paramSp.setContentHuggingPriority(.defaultLow, for: .horizontal)

        paramRow.addArrangedSubview(thinkingCheck)
        paramRow.addArrangedSubview(effortPopup)
        paramRow.addArrangedSubview(tempCheck)
        paramRow.addArrangedSubview(tempField)
        paramRow.addArrangedSubview(tempStepper)
        paramRow.addArrangedSubview(paramSp)
        addFullWidth(paramRow, to: engInner)

        // Options checkboxes row
        let optRow = NSStackView()
        optRow.orientation = .horizontal
        optRow.spacing = 10
        for chk in [alwaysOnTopCheck, hideHoverCheck, splitSpreadCheck, hideCaptureCheck] {
            chk.font = .systemFont(ofSize: 11.5)
            chk.target = self
            chk.action = #selector(optionToggleChanged)
            optRow.addArrangedSubview(chk)
        }
        addFullWidth(optRow, to: engInner)

        addFullWidth(engCard, to: setupStack)
        addFullWidth(setupStack, to: rootStack)

        // 6. Status bar
        let statusCard = CardBox()
        let statusInner = NSStackView()
        statusInner.orientation = .horizontal
        statusInner.alignment = .centerY
        statusInner.spacing = 8
        statusInner.edgeInsets = NSEdgeInsets(top: 8, left: 10, bottom: 8, right: 10)
        pinInside(statusInner, parent: statusCard)

        statusDot.wantsLayer = true
        statusDot.layer?.cornerRadius = 4
        statusDot.layer?.backgroundColor = NSColor(calibratedRed: 0.055, green: 0.647, blue: 0.914, alpha: 1).cgColor
        statusDot.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            statusDot.widthAnchor.constraint(equalToConstant: 8),
            statusDot.heightAnchor.constraint(equalToConstant: 8),
        ])

        statusLabel.font = .systemFont(ofSize: 12)
        statusLabel.maximumNumberOfLines = 3
        statusLabel.setContentHuggingPriority(.defaultLow, for: .horizontal)

        statusInner.addArrangedSubview(statusDot)
        statusInner.addArrangedSubview(statusLabel)
        addFullWidth(statusCard, to: rootStack)
    }

    private func makeFieldLabel(_ text: String) -> NSTextField {
        let lbl = NSTextField(labelWithString: text)
        lbl.font = .systemFont(ofSize: 12, weight: .semibold)
        lbl.textColor = NSColor(calibratedRed: 0.278, green: 0.333, blue: 0.412, alpha: 1)
        return lbl
    }

    private func addFullWidth(_ view: NSView, to stack: NSStackView) {
        view.translatesAutoresizingMaskIntoConstraints = false
        stack.addArrangedSubview(view)
        view.leadingAnchor.constraint(equalTo: stack.leadingAnchor, constant: stack.edgeInsets.left).isActive = true
        view.trailingAnchor.constraint(equalTo: stack.trailingAnchor, constant: -stack.edgeInsets.right).isActive = true
    }

    private func pinInside(_ child: NSView, parent: NSView) {
        child.translatesAutoresizingMaskIntoConstraints = false
        parent.addSubview(child)
        NSLayoutConstraint.activate([
            child.topAnchor.constraint(equalTo: parent.topAnchor),
            child.bottomAnchor.constraint(equalTo: parent.bottomAnchor),
            child.leadingAnchor.constraint(equalTo: parent.leadingAnchor),
            child.trailingAnchor.constraint(equalTo: parent.trailingAnchor),
        ])
    }

    private func selectedProvider() -> String {
        switch providerPopup.indexOfSelectedItem {
        case 1: return "gemini"
        case 2: return "llamacpp"
        default: return "claude"
        }
    }

    private func syncUIFromSettings() {
        suppressCallbacks = true
        defer { suppressCallbacks = false }

        switch settings.provider {
        case "gemini": providerPopup.selectItem(at: 1)
        case "llamacpp": providerPopup.selectItem(at: 2)
        default: providerPopup.selectItem(at: 0)
        }

        contextTextView.string = settings.translation_context
        thinkingCheck.state = settings.thinking_enabled ? .on : .off
        let effortIdx = THINKING_EFFORTS.firstIndex(where: { $0.value == settings.thinking_effort }) ?? 1
        effortPopup.selectItem(at: effortIdx)

        tempCheck.state = settings.temperature_enabled ? .on : .off
        tempStepper.doubleValue = settings.temperature
        tempField.stringValue = String(format: "%.2f", settings.temperature)

        alwaysOnTopCheck.state = settings.always_on_top ? .on : .off
        hideHoverCheck.state = settings.hide_bubble_on_hover ? .on : .off
        splitSpreadCheck.state = settings.split_two_page_spread ? .on : .off
        hideCaptureCheck.state = settings.hide_from_capture ? .on : .off

        refreshProviderFields()
        syncParamControls()
        updateRegionLabel()
    }

    private func refreshProviderFields() {
        let p = settings.provider
        let isLocal = (p == "llamacpp")
        serverLabel.isHidden = !isLocal
        serverRow.isHidden = !isLocal

        modelCombo.removeAllItems()
        let keyVal: String
        if p == "claude" {
            modelCombo.addItems(withObjectValues: CLAUDE_MODELS)
            modelCombo.stringValue = settings.claude_model
            keyVal = settings.anthropic_api_key
            keyLabel.stringValue = "Anthropic API key"
            secureKeyField.placeholderString = "sk-ant-..."
            plainKeyField.placeholderString = "sk-ant-..."
        } else if p == "gemini" {
            modelCombo.addItems(withObjectValues: GEMINI_MODELS)
            modelCombo.stringValue = settings.gemini_model
            keyVal = settings.gemini_api_key
            keyLabel.stringValue = "Gemini API key"
            secureKeyField.placeholderString = "AIza..."
            plainKeyField.placeholderString = "AIza..."
        } else {
            let m = settings.llamacpp_model.trimmingCharacters(in: .whitespacesAndNewlines)
            if !m.isEmpty {
                modelCombo.addItem(withObjectValue: m)
            }
            modelCombo.addItem(withObjectValue: "auto")
            modelCombo.stringValue = m.isEmpty ? "auto" : m
            serverUrlField.stringValue = settings.llamacpp_base_url
            keyVal = settings.llamacpp_api_key
            keyLabel.stringValue = "Bearer API key (optional)"
            secureKeyField.placeholderString = "Optional token..."
            plainKeyField.placeholderString = "Optional token..."
        }

        secureKeyField.stringValue = keyVal
        plainKeyField.stringValue = keyVal
    }

    private func syncParamControls() {
        let thinkingOn = (thinkingCheck.state == .on)
        let model = modelCombo.stringValue
        let allowTemp = supportsTemperature(provider: selectedProvider(), model: model) && !thinkingOn

        effortPopup.isEnabled = thinkingOn
        tempCheck.isEnabled = allowTemp
        tempField.isEnabled = allowTemp && (tempCheck.state == .on)
        tempStepper.isEnabled = allowTemp && (tempCheck.state == .on)
    }

    private func updateRegionLabel() {
        if let r = settings.region, r.count == 4 {
            regionChip.stringValue = " Area: \(r[2])×\(r[3]) (\(r[0]), \(r[1]))"
            fullBtn.isEnabled = true
        } else {
            regionChip.stringValue = " Area: Full Screen"
            fullBtn.isEnabled = false
        }
    }

    private func applyWindowBehavior() {
        guard let win = window else { return }
        win.hidesOnDeactivate = false
        win.sharingType = settings.hide_from_capture ? .none : .readOnly
        if settings.always_on_top {
            win.level = .statusBar
            win.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        } else {
            win.level = .normal
            win.collectionBehavior = []
        }
    }

    private func fitWindowHeight() {
        guard let win = window else { return }
        rootStack.layoutSubtreeIfNeeded()
        let size = rootStack.fittingSize
        if size.height > 100 {
            let oldFrame = win.frame
            let newContentH = size.height
            let newWindowSize = win.frameRect(forContentRect: NSRect(x: 0, y: 0, width: 468, height: newContentH)).size
            let dy = newWindowSize.height - oldFrame.height
            win.setFrame(
                NSRect(
                    x: oldFrame.origin.x,
                    y: oldFrame.origin.y - dy,
                    width: 468,
                    height: newWindowSize.height
                ),
                display: true
            )
        }
    }

    private func commitSettingsFromUI() {
        guard !suppressCallbacks else { return }
        contextDebounceTimer?.invalidate()
        contextDebounceTimer = nil

        let prevCtx = settings.translation_context.trimmingCharacters(in: .whitespacesAndNewlines)
        let newCtx = contextTextView.string.trimmingCharacters(in: .whitespacesAndNewlines)
        let contextChanged = (newCtx != prevCtx)

        let prov = selectedProvider()
        settings.provider = prov
        settings.translation_context = newCtx
        settings.thinking_enabled = (thinkingCheck.state == .on)
        let effIdx = max(0, min(THINKING_EFFORTS.count - 1, effortPopup.indexOfSelectedItem))
        settings.thinking_effort = THINKING_EFFORTS[effIdx].value
        settings.temperature_enabled = (tempCheck.state == .on) && !settings.thinking_enabled
        let clampedTemp = max(0.0, min(2.0, tempStepper.doubleValue))
        settings.temperature = (clampedTemp * 100.0).rounded() / 100.0

        settings.always_on_top = (alwaysOnTopCheck.state == .on)
        settings.hide_bubble_on_hover = (hideHoverCheck.state == .on)
        settings.split_two_page_spread = (splitSpreadCheck.state == .on)
        settings.hide_from_capture = (hideCaptureCheck.state == .on)

        let modelText = modelCombo.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
        let keyText = (keyVisible ? plainKeyField.stringValue : secureKeyField.stringValue)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let urlText = serverUrlField.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
        if !urlText.isEmpty {
            settings.llamacpp_base_url = urlText
        }

        if prov == "claude" {
            if !modelText.isEmpty { settings.claude_model = modelText }
            settings.anthropic_api_key = keyText
        } else if prov == "gemini" {
            if !modelText.isEmpty { settings.gemini_model = modelText }
            settings.gemini_api_key = keyText
        } else {
            settings.llamacpp_model = (modelText.lowercased() == "auto") ? "" : modelText
            settings.llamacpp_api_key = keyText
        }

        applyWindowBehavior()
        onSettingsChanged?(settings, contextChanged)
    }

    @objc private func toggleCompact() {
        compactMode.toggle()
        setupStack.isHidden = compactMode
        compactBtn.title = compactMode ? "Expand" : "Compact"
        fitWindowHeight()
    }

    @objc private func didTapTranslate() {
        commitSettingsFromUI()
        onTranslate?()
    }

    @objc private func didTapLive() {
        commitSettingsFromUI()
        onToggleLive?()
    }

    @objc private func didTapPickRegion() {
        onPickRegion?()
    }

    @objc private func didTapFullScreen() {
        onClearRegion?()
    }

    @objc private func didTapHideOverlay() {
        onToggleHideOverlay?()
    }

    @objc private func didTapClearOverlay() {
        onClearOverlay?()
    }

    @objc private func didTapResetHistory() {
        onResetHistory?()
    }

    @objc private func providerChanged() {
        guard !suppressCallbacks else { return }
        settings.provider = selectedProvider()
        suppressCallbacks = true
        refreshProviderFields()
        syncParamControls()
        suppressCallbacks = false
        fitWindowHeight()
        commitSettingsFromUI()
        if settings.provider == "llamacpp" && settings.llamacpp_model.isEmpty {
            didTapFetchModels()
        }
    }

    @objc private func modelChanged() {
        syncParamControls()
        commitSettingsFromUI()
    }

    func comboBoxSelectionDidChange(_ notification: Notification) {
        DispatchQueue.main.async {
            self.syncParamControls()
            self.commitSettingsFromUI()
        }
    }

    @objc private func serverUrlEdited() {
        commitSettingsFromUI()
    }

    @objc private func didTapFetchModels() {
        commitSettingsFromUI()
        let url = serverUrlField.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
        let targetUrl = url.isEmpty ? DEFAULT_LLAMACPP_BASE_URL : url
        let key = (keyVisible ? plainKeyField.stringValue : secureKeyField.stringValue)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        setLlamaCppFetchLoading(true)
        onFetchModels?(targetUrl, key)
    }

    @objc private func toggleKeyVisibility() {
        keyVisible.toggle()
        if keyVisible {
            plainKeyField.stringValue = secureKeyField.stringValue
        } else {
            secureKeyField.stringValue = plainKeyField.stringValue
        }
        secureKeyField.isHidden = keyVisible
        plainKeyField.isHidden = !keyVisible
        toggleKeyBtn.title = keyVisible ? "Hide" : "Show"
    }

    @objc private func paramControlChanged() {
        syncParamControls()
        commitSettingsFromUI()
    }

    @objc private func tempStepperChanged() {
        tempField.stringValue = String(format: "%.2f", tempStepper.doubleValue)
        commitSettingsFromUI()
    }

    @objc private func optionToggleChanged() {
        commitSettingsFromUI()
    }

    func controlTextDidChange(_ obj: Notification) {
        guard !suppressCallbacks else { return }
        guard let field = obj.object as? NSTextField else { return }
        if field == secureKeyField {
            plainKeyField.stringValue = secureKeyField.stringValue
            commitSettingsFromUI()
        } else if field == plainKeyField {
            secureKeyField.stringValue = plainKeyField.stringValue
            commitSettingsFromUI()
        } else if field == modelCombo {
            syncParamControls()
            commitSettingsFromUI()
        } else if field == tempField {
            if let v = Double(tempField.stringValue) {
                tempStepper.doubleValue = max(0.0, min(2.0, v))
                commitSettingsFromUI()
            }
        }
    }

    func textDidChange(_ notification: Notification) {
        guard !suppressCallbacks else { return }
        contextDebounceTimer?.invalidate()
        contextDebounceTimer = Timer.scheduledTimer(withTimeInterval: 0.4, repeats: false) { [weak self] _ in
            self?.commitSettingsFromUI()
        }
    }
}
