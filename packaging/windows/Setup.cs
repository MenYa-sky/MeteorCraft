using System;
using System.ComponentModel;
using System.Drawing;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;

internal static class Setup {
    [STAThread]
    private static int Main() {
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        using (var wizard = new SetupWizard())
            return wizard.ShowDialog() == DialogResult.OK ? 0 : 1;
    }
}

internal sealed class SetupWizard : Form {
    private static readonly Color Surface = Color.FromArgb(33, 33, 33);
    private static readonly Color TextColor = Color.FromArgb(242, 242, 242);
    private static readonly Color Secondary = Color.FromArgb(170, 170, 170);
    private static readonly Color Amber = Color.FromArgb(242, 179, 91);
    private readonly Label step = new Label();
    private readonly Label heading = new Label();
    private readonly Label description = new Label();
    private readonly TextBox location = new TextBox();
    private readonly ProgressBar progress = new ProgressBar();
    private readonly Button browse;
    private readonly Button back;
    private readonly Button next;
    private readonly Button cancel;
    private readonly string installed;
    private CancellationTokenSource cancellation;
    private int page;
    private bool succeeded;

    internal SetupWizard() {
        var version = typeof(Setup).Assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>();
        Text = "MeteorCraft " + version.InformationalVersion + " 安装向导";
        Icon = System.Drawing.Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        Font = new Font("Microsoft YaHei UI", 10);
        AutoScaleMode = AutoScaleMode.Dpi;
        ClientSize = new Size(560, 324);
        StartPosition = FormStartPosition.CenterScreen;
        FormBorderStyle = FormBorderStyle.FixedDialog;
        MaximizeBox = false;
        MinimizeBox = false;
        BackColor = SystemInformation.HighContrast ? SystemColors.Window : Surface;
        ForeColor = SystemInformation.HighContrast ? SystemColors.WindowText : TextColor;

        step.SetBounds(28, 24, 504, 24);
        step.ForeColor = SystemInformation.HighContrast ? ForeColor : Amber;
        heading.SetBounds(28, 57, 504, 42);
        heading.Font = new Font(Font.FontFamily, 19, FontStyle.Bold);
        description.SetBounds(28, 112, 504, 86);
        description.ForeColor = SystemInformation.HighContrast ? ForeColor : Secondary;
        location.SetBounds(28, 215, 396, 28);
        location.AccessibleName = "安装位置";
        if (!SystemInformation.HighContrast) {
            location.BackColor = Color.FromArgb(18, 18, 18);
            location.ForeColor = TextColor;
        }
        progress.SetBounds(28, 217, 504, 22);
        progress.AccessibleName = "安装进度";
        browse = AddButton("浏览…", 432, 212, 100, PickFolder);
        back = AddButton("上一步", 218, 272, 96, delegate { ShowPage(0); });
        cancel = AddButton("取消", 326, 272, 96, CancelSetup);
        next = AddButton("下一步", 434, 272, 98, Advance);
        if (!SystemInformation.HighContrast) {
            next.BackColor = Amber;
            next.ForeColor = Color.FromArgb(42, 26, 4);
        }
        Controls.AddRange(new Control[] { step, heading, description, location, progress });
        location.TabIndex = 0;
        browse.TabIndex = 1;
        back.TabIndex = 2;
        next.TabIndex = 3;
        cancel.TabIndex = 4;
        AcceptButton = next;
        CancelButton = cancel;
        cancel.DialogResult = DialogResult.None;

        installed = Installer.InstalledFolder(SetupProduct.Code);
        location.Text = installed ?? Installer.PreviousFolder() ?? Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Programs", "MeteorCraft");
        ShowPage(0);
    }

    private Button AddButton(string title, int x, int y, int width, EventHandler handler) {
        var button = new Button { Text = title };
        button.SetBounds(x, y, width, 32);
        if (!SystemInformation.HighContrast) {
            button.FlatStyle = FlatStyle.Flat;
            button.FlatAppearance.BorderColor = Color.FromArgb(86, 86, 86);
            button.BackColor = Color.FromArgb(50, 50, 50);
        }
        button.Click += handler;
        Controls.Add(button);
        return button;
    }

    private void ShowPage(int value) {
        page = value;
        location.Visible = browse.Visible = back.Visible = page == 1;
        progress.Visible = page == 2 || (page == 3 && succeeded);
        cancel.Visible = page < 3;
        next.Enabled = page != 2;
        step.Text = new[] { "1 / 4   开始", "2 / 4   安装位置", "3 / 4   安装进度", "4 / 4   安装结果" }[page];
        switch (page) {
            case 0:
                heading.Text = "欢迎安装 MeteorCraft";
                description.Text = "安装向导将为当前 Windows 用户安装 MeteorCraft，并创建开始菜单和桌面快捷方式。";
                next.Text = "下一步";
                next.Focus();
                break;
            case 1:
                heading.Text = "选择安装位置";
                description.Text = installed == null
                    ? "输入本地文件夹路径，或点击「浏览」选择文件夹。"
                    : "当前版本已安装。可在原位置修复。如需将同一版本安装到其他位置，请先通过 Windows「已安装的应用」卸载。";
                location.ReadOnly = installed != null;
                browse.Enabled = installed == null;
                next.Text = installed == null ? "安装" : "修复";
                location.Focus();
                break;
            case 2:
                heading.Text = "正在安装 MeteorCraft";
                next.Text = "完成";
                cancel.Focus();
                break;
            case 3:
                next.Text = succeeded ? "完成" : "关闭";
                next.Focus();
                break;
        }
    }

    private void PickFolder(object sender, EventArgs e) {
        using (var dialog = new FolderBrowserDialog { Description = "选择 MeteorCraft 安装位置" }) {
            if (Directory.Exists(location.Text)) dialog.SelectedPath = location.Text;
            if (dialog.ShowDialog(this) == DialogResult.OK)
                location.Text = dialog.SelectedPath;
        }
    }

    private void Advance(object sender, EventArgs e) {
        if (page == 0) ShowPage(1);
        else if (page == 1) Install();
        else if (page == 3) {
            DialogResult = succeeded ? DialogResult.OK : DialogResult.Cancel;
            Close();
        }
    }

    private void CancelSetup(object sender, EventArgs e) {
        if (page != 2) {
            DialogResult = DialogResult.Cancel;
            Close();
            return;
        }
        cancellation.Cancel();
        cancel.Enabled = false;
        description.Text = "正在取消安装，请等待 Windows Installer 完成清理。";
    }

    protected override void OnFormClosing(FormClosingEventArgs e) {
        if (page == 2) {
            CancelSetup(this, EventArgs.Empty);
            e.Cancel = true;
        }
        base.OnFormClosing(e);
    }

    private static string CheckedLocation(string input) {
        string path = input.Trim();
        if (path.Length < 4 || path[1] != ':' || (path[2] != '\\' && path[2] != '/')
            || path.IndexOfAny(Path.GetInvalidPathChars()) >= 0)
            throw new ArgumentException("请选择本地磁盘上的文件夹，例如 D:\\Apps\\MeteorCraft。");
        path = Path.GetFullPath(path).TrimEnd('\\');
        if (path.Length <= 3 || File.Exists(path))
            throw new ArgumentException("请选择磁盘内的文件夹。");
        return path;
    }

    private async void Install() {
        string target;
        try {
            target = CheckedLocation(location.Text);
        } catch (Exception ex) {
            MessageBox.Show(this, ex.Message, "请检查安装位置", MessageBoxButtons.OK, MessageBoxIcon.Warning);
            location.Focus();
            return;
        }
        ShowPage(2);
        progress.Value = 0;
        description.Text = "正在读取安装包…";
        cancellation = new CancellationTokenSource();
        var updates = new Progress<InstallUpdate>(update => {
            if (page != 2 || cancellation.IsCancellationRequested) return;
            progress.Value = update.Percent;
            description.Text = update.Message + "  " + update.Percent + "%";
        });
        try {
            bool restart = await Task.Run(() => Installer.Install(target, installed != null, cancellation.Token, updates));
            succeeded = true;
            progress.Value = 100;
            heading.Text = "安装完成";
            description.Text = (restart ? "请重新启动 Windows 以完成安装。" : "100% · 可从开始菜单或桌面打开 MeteorCraft。")
                + Environment.NewLine + target;
        } catch (OperationCanceledException) {
            heading.Text = "安装已取消";
            description.Text = "可以关闭向导，稍后重新安装。";
        } catch (Exception ex) {
            heading.Text = "安装未完成";
            description.Text = ex.Message;
        } finally {
            ShowPage(3);
            cancellation.Dispose();
        }
    }
}

internal sealed class InstallUpdate {
    internal readonly int Percent;
    internal readonly string Message;

    internal InstallUpdate(int percent, string message) {
        Percent = percent;
        Message = message;
    }
}

internal static class Installer {
    private const uint Fatal = 0x00000000, Error = 0x01000000, Action = 0x08000000, Data = 0x09000000, Progress = 0x0A000000;
    private const int UiNone = 2, Cancel = 2, Handled = 1;
    private delegate int UiHandler(IntPtr context, uint type, uint record);

    [DllImport("msi.dll", CharSet = CharSet.Unicode)]
    private static extern uint MsiInstallProduct(string package, string properties);
    [DllImport("msi.dll")]
    private static extern int MsiSetInternalUI(int level, IntPtr owner);
    [DllImport("msi.dll")]
    private static extern uint MsiSetExternalUIRecord(UiHandler handler, uint filter, IntPtr context, IntPtr previous);
    [DllImport("msi.dll")]
    private static extern int MsiRecordGetInteger(uint record, uint field);
    [DllImport("msi.dll", CharSet = CharSet.Unicode)]
    private static extern uint MsiFormatRecord(uint install, uint record, StringBuilder text, ref int length);
    [DllImport("msi.dll", CharSet = CharSet.Unicode)]
    private static extern int MsiGetComponentPath(string product, string component, StringBuilder path, ref int length);
    [DllImport("msi.dll", CharSet = CharSet.Unicode)]
    private static extern uint MsiEnumRelatedProducts(string family, int reserved, int index, StringBuilder product);

    internal static string InstalledFolder(string product) {
        var path = new StringBuilder(32768);
        int length = path.Capacity;
        const int Local = 3;
        return MsiGetComponentPath(product, SetupProduct.RootComponent, path, ref length) == Local
            ? Path.GetDirectoryName(path.ToString()) : null;
    }

    internal static string PreviousFolder() {
        var product = new StringBuilder(39);
        for (int index = 0; MsiEnumRelatedProducts(SetupProduct.Family, 0, index, product) == 0; index++) {
            string folder = InstalledFolder(product.ToString());
            if (folder != null) return folder;
        }
        return null;
    }

    internal static bool Install(string target, bool repair, CancellationToken token, IProgress<InstallUpdate> updates) {
        string folder = Path.Combine(Path.GetTempPath(), "MeteorCraft-setup-" + Guid.NewGuid().ToString("N"));
        string package = Path.Combine(folder, "MeteorCraft.msi");
        Directory.CreateDirectory(folder);
        try {
            using (var source = typeof(Setup).Assembly.GetManifestResourceStream("MeteorCraft.msi"))
            using (var output = new FileStream(package, FileMode.CreateNew, FileAccess.Write)) {
                byte[] buffer = new byte[1024 * 1024];
                int read;
                while ((read = source.Read(buffer, 0, buffer.Length)) != 0) {
                    token.ThrowIfCancellationRequested();
                    output.Write(buffer, 0, read);
                }
            }
            token.ThrowIfCancellationRequested();
            updates.Report(new InstallUpdate(0, "正在准备安装…"));
            var progress = new MsiProgress();
            string error = null;
            bool cancelSent = false;
            UiHandler callback = delegate(IntPtr context, uint type, uint record) {
                type &= 0xFF000000;
                if (type == Fatal || type == Error) {
                    var text = new StringBuilder(1024);
                    int size = text.Capacity;
                    if (MsiFormatRecord(0, record, text, ref size) == 0 && text.Length > 0)
                        error = text.ToString();
                    return 0;
                }
                if (token.IsCancellationRequested && !cancelSent) {
                    cancelSent = true;
                    return Cancel;
                }
                if (type == Progress || type == Data || type == Action) {
                    if (progress.Read(type, record))
                        updates.Report(new InstallUpdate(progress.Percent, "正在安装…"));
                }
                return Handled;
            };
            int oldLevel = MsiSetInternalUI(UiNone, IntPtr.Zero);
            uint result;
            try {
                const uint filter = (1U << 0) | (1U << 1) | (1U << 8) | (1U << 9) | (1U << 10);
                uint registration = MsiSetExternalUIRecord(callback, filter, IntPtr.Zero, IntPtr.Zero);
                if (registration != 0) throw new Win32Exception((int)registration);
                string options = "REBOOT=ReallySuppress INSTALLDIR=\"" + target + "\"";
                if (repair) options += " REINSTALL=ALL REINSTALLMODE=vomus";
                result = MsiInstallProduct(package, options);
            } finally {
                MsiSetExternalUIRecord(null, 0, IntPtr.Zero, IntPtr.Zero);
                MsiSetInternalUI(oldLevel, IntPtr.Zero);
                GC.KeepAlive(callback);
            }
            if (result == 1602) throw new OperationCanceledException();
            if (result == 3010 || result == 1641) return true;
            if (result != 0)
                throw new InvalidOperationException("Windows Installer 错误 " + result + "。"
                    + Environment.NewLine + (error ?? new Win32Exception((int)result).Message));
            return false;
        } finally {
            try {
                File.Delete(package);
                Directory.Delete(folder);
            } catch (IOException) {
                // Cleanup must not mask the Windows Installer result.
            } catch (UnauthorizedAccessException) {
            }
        }
    }

    private sealed class MsiProgress {
        private long total, current;
        private int direction = 1;
        private int perAction;
        internal int Percent { get; private set; }

        internal bool Read(uint type, uint record) {
            if (type == Action) {
                perAction = 0;
            } else if (type == Data) {
                current += (long)direction * perAction;
            } else {
                int kind = MsiRecordGetInteger(record, 1);
                int ticks = MsiRecordGetInteger(record, 2);
                switch (kind) {
                    case 0:
                        total = Math.Max(0, ticks);
                        direction = MsiRecordGetInteger(record, 3) == 0 ? 1 : -1;
                        current = direction == 1 ? 0 : total;
                        perAction = 0;
                        // The script-generation pass precedes real file installation.
                        if (MsiRecordGetInteger(record, 4) == 1) total = 0;
                        break;
                    case 1:
                        perAction = MsiRecordGetInteger(record, 3) == 0 ? 0 : ticks;
                        break;
                    case 2:
                        current += (long)direction * ticks;
                        break;
                    case 3:
                        total += ticks;
                        if (direction == -1) current += ticks;
                        break;
                }
            }
            if (total <= 0 || direction < 0) return false;
            int next = (int)Math.Min(99L, Math.Max(0L, current) * 100 / total);
            if (next <= Percent) return false;
            Percent = next;
            return true;
        }
    }
}
