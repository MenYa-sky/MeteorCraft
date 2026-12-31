using System;
using System.Diagnostics;
using System.IO;
using System.Security.Cryptography;
using System.Runtime.InteropServices;
using System.Windows.Forms;

internal static class Launcher {
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern IntPtr CreateJobObject(IntPtr security, string name);
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern bool SetInformationJobObject(IntPtr job, int kind, IntPtr data, uint length);
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);

    // The launcher is the only owner of the handle. Children inherit membership,
    // not the handle. Terminate stragglers even if the UI or launcher crashes.
    static void OwnProcessTree() {
        IntPtr job = CreateJobObject(IntPtr.Zero, null);
        // JOBOBJECT_EXTENDED_LIMIT_INFORMATION on Windows x64.
        byte[] limits = new byte[144];
        BitConverter.GetBytes(0x2000).CopyTo(limits, 16); // KILL_ON_JOB_CLOSE
        var pin = GCHandle.Alloc(limits, GCHandleType.Pinned);
        try {
            if (job == IntPtr.Zero || !SetInformationJobObject(job, 9, pin.AddrOfPinnedObject(), (uint)limits.Length)
                || !AssignProcessToJobObject(job, Process.GetCurrentProcess().Handle))
                throw new System.ComponentModel.Win32Exception(Marshal.GetLastWin32Error());
        } finally { pin.Free(); }
    }

    static string Digest(string path) {
        using (var file = File.OpenRead(path))
        using (var hash = SHA256.Create())
            return BitConverter.ToString(hash.ComputeHash(file)).Replace("-", "").ToLowerInvariant();
    }

    static void Verify(string root, bool full) {
        string inventory = Path.Combine(root, "runtime", "inventory.txt");
        if (Digest(inventory) != Build.Inventory) throw new InvalidDataException("运行清单损坏");
        foreach (string line in File.ReadLines(inventory)) {
            string rel = line.Substring(65);
            string path = Path.Combine(root, rel);
            if (!full && rel.StartsWith("runtime/Lib/")) continue;
            if (!full && rel.StartsWith("runtime/DevTools/")) continue;
            if (!File.Exists(path) || (File.GetAttributes(path) & FileAttributes.ReparsePoint) != 0 ||
                Digest(path) != line.Substring(0,64))
                throw new InvalidDataException("组件缺失或内容已变更 · " + rel);
        }
    }

    [STAThread]
    static int Main(string[] args) {
        bool check = Array.IndexOf(args,"--self-test") >= 0;
        try {
            string root = AppDomain.CurrentDomain.BaseDirectory;
            bool warp = false;
            string project = null;
            for (int i = 0; i < args.Length; i++) {
                string value = args[i];
                if (value == "--self-test") continue;
                if (value == "--warp") { warp = true; continue; }
                if (value == "--project" && i+1 < args.Length) value = args[++i];
                if (project != null || !String.Equals(Path.GetExtension(value), ".mcproj", StringComparison.OrdinalIgnoreCase))
                    throw new ArgumentException("MeteorCraft.exe [--warp] [--self-test] [--project] [file.mcproj]");
                project = Path.GetFullPath(value);
                if (!File.Exists(project)) throw new FileNotFoundException("工程文件不存在 · " + project);
            }
            Verify(root,check);
            OwnProcessTree();
            string command = "-I -B -X utf8 \"" + Path.Combine(root, "launch.py") + "\"";
            if (warp) command += " --warp";
            if (check) command += " --self-test";
            if (project != null) command += " --project \"" + project + "\"";
            var info = new ProcessStartInfo(Path.Combine(root, @"runtime\python.exe"), command);
            info.UseShellExecute = false;
            info.CreateNoWindow = true;
            info.WorkingDirectory = root;
            foreach (string key in new[]{"PYTHONHOME","PYTHONPATH","QT_PLUGIN_PATH","QT_QPA_PLATFORM_PLUGIN_PATH",
                      "QML2_IMPORT_PATH","QT_STYLE_OVERRIDE","AI_STUDIO_DEVTOOLS","METEOR_CACHE_ROOT","METEOR_CONFIG_HOME","METEOR_PROJECT_DATA"})
                info.EnvironmentVariables.Remove(key);
            info.EnvironmentVariables["QT_QPA_PLATFORM"] = check ? "offscreen" : "windows";
            using (var app = Process.Start(info)) {
                app.WaitForExit();
                if (app.ExitCode != 0)
                    throw new InvalidOperationException("MeteorCraft 启动或运行异常，退出码 " + app.ExitCode);
            }
            return 0;
        } catch (Exception error) {
            try {
                string logs = Path.Combine(Environment.GetEnvironmentVariable("LOCALAPPDATA"), @"MeteorCraft\Data\1.4\logs");
                Directory.CreateDirectory(logs);
                File.AppendAllText(Path.Combine(logs, "launcher.log"), DateTime.Now+" "+error.Message+Environment.NewLine);
            } catch (Exception) {}
            if (!check) MessageBox.Show(error.Message, "MeteorCraft 1.4.0", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
