using BurrowLM;

if (args.Length < 1) { Console.Error.WriteLine("usage: BurrowLM.Smoke model.gguf [embedder.gguf]"); return 2; }
int failures = 0;
void Check(bool ok, string what) { Console.WriteLine($"{(ok ? "ok  " : "FAIL")} {what}"); if (!ok) failures++; }

var d = LLM.GetDeviceInfo();
Console.WriteLine($"burrowlm {LLM.Version}; RAM {d.RamTotalBytes >> 20} MB; GPUs {d.GpuCount} {d.GpuName}");

using var llm = LLM.Load(args[0]);
Console.WriteLine(llm.Info);
var greedy = new GenerationOptions { MaxTokens = 12, Temperature = 0 };

var streamed = new System.Text.StringBuilder();
var text = llm.Complete("The capital of France is", greedy, p => { streamed.Append(p); return true; });
Check(text.Contains("Paris") && text == streamed.ToString(), $"complete + streaming: {text.Trim()}");

var label = llm.Classify("I absolutely love this phone!", new[] { "positive", "negative", "neutral" });
Check(label == "positive", $"classify: {label}");

var json = llm.ExtractJson("Maria is 34 years old and lives in Lisbon.", new[] { "name", "age", "city" });
Check(json.TrimStart().StartsWith("{") && json.Contains("\"city\""), $"extract: {json.ReplaceLineEndings(" ")}");

var answer = llm.Answer("When does the office open?", "The new office opens in March 2027.");
Check(answer.Contains("March"), $"answer: {answer}");

int pieces = 0;
llm.Complete("Count from 1 to 100:", new GenerationOptions { MaxTokens = 200, Temperature = 0 }, _ => ++pieces < 5);
Check(pieces == 5, "early stop from callback");

using (var chat = llm.NewChat("Keep answers short."))
{
    chat.Send("My name is Arun.", new GenerationOptions { MaxTokens = 32, Temperature = 0 });
    var r = chat.Send("What is my name?", new GenerationOptions { MaxTokens = 32, Temperature = 0 });
    Check(r.Contains("Arun"), $"chat memory: {r}");
}

using var embedder = args.Length > 1 ? LLM.Load(args[1]) : null;
using (var idx = DocumentIndex.Create(embedder ?? llm))
{
    idx.Add("hr", "Employees get 24 days of paid vacation per year. Unused days carry over until March 31.");
    idx.Add("it", "Reset your password in the self-service portal. Printers are on the second floor.");
    var hits = idx.Search("How do I reset my password?", 1);
    Check(hits.Count == 1 && hits[0].DocId == "it", $"index search: {hits.FirstOrDefault()?.DocId}");
    var a = idx.Ask(llm, "Until when do unused vacation days carry over?", 2);
    Check(a.Text.Contains("March") && a.Sources.Any(s => s.DocId == "hr"), $"index ask: {a.Text} (sources: {string.Join(",", a.Sources.Select(s => s.DocId))})");
    var key = LLM.GenerateKey();
    var path = Path.Combine(Path.GetTempPath(), "burrowlm-smoke-index.brwm");
    idx.Save(path, key);
    using (var re = DocumentIndex.Load(embedder ?? llm, path, key)) Check(re.Count == idx.Count, "encrypted index save/load");
    try { DocumentIndex.Load(embedder ?? llm, path, LLM.GenerateKey()); Check(false, "wrong key rejected"); }
    catch (LLMException e) { Check(e.Code == LLMException.Decrypt, "wrong key rejected"); }
    File.Delete(path);
}

try { LLM.LoadEncrypted(args[0], new byte[32]); Check(false, "plain file rejected as encrypted"); }
catch (LLMException e) { Check(e.Code == LLMException.Decrypt, "plain file rejected as encrypted"); }

Console.WriteLine(failures == 0 ? "all checks passed" : $"{failures} check(s) failed");
return failures == 0 ? 0 : 1;
