// verify_unity.py 専用。比較用に複製したプロジェクトでのみ実行する。
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;

public static class SophiaComparison
{
    [Serializable] class Part
    {
        public string owner, material, texture;
        public int width, height, count, indices;
        public float[] color, emission;
        public float metallic, roughness;
        public bool doubleSided;
    }

    [Serializable] class Frame
    {
        public int index;
        public float[] eye, forward, up, checks;
        public float fov, near, far;
    }

    [Serializable] class Lamp
    {
        public float[] direction, position, color;
        public float ambient, diffuse, range, intensity;
    }

    [Serializable] class Take
    {
        public int width, height;
        public float ev, bloom;
        public float[] background;
        public Lamp sun;
        public Lamp[] lights;
        public Part[] meshes;
        public Frame[] frames;
    }

    [Serializable] class Report
    {
        public string unity = Application.unityVersion;
        public string gpu = SystemInfo.graphicsDeviceName;
        public float maxErrorPixels;
        public double[] ms;
    }

    static Vector3 Point(float[] v, int i = 0) => new Vector3(v[i], v[i + 1], -v[i + 2]);
    static Color RGB(float[] v) => new Color(v[0], v[1], v[2], 1);

    static Camera SetUp(Take take)
    {
        EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        if (!(GraphicsSettings.currentRenderPipeline is UniversalRenderPipelineAsset))
            throw new InvalidOperationException("URP が有効ではありません");

        Shader.SetGlobalFloat("_SophiaBlackoutMul", 1f);
        RenderSettings.ambientMode = AmbientMode.Flat;
        RenderSettings.ambientLight = (Color.white * take.sun.ambient).gamma;
        var sun = new GameObject("Sun").AddComponent<Light>();
        sun.type = LightType.Directional;
        sun.transform.forward = -Point(take.sun.direction);
        sun.color = RGB(take.sun.color).gamma;
        sun.intensity = take.sun.diffuse;
        sun.shadows = LightShadows.Soft;
        RenderSettings.sun = sun;
        foreach (var spec in take.lights)
        {
            var light = new GameObject("Point").AddComponent<Light>();
            light.type = LightType.Point;
            light.transform.position = Point(spec.position);
            light.color = RGB(spec.color).gamma;
            light.intensity = spec.intensity;
            light.range = spec.range;
        }
        var camera = new GameObject("Camera").AddComponent<Camera>();
        camera.enabled = false;
        camera.clearFlags = CameraClearFlags.SolidColor;
        camera.backgroundColor = RGB(take.background).gamma;
        camera.allowHDR = true;
        camera.aspect = (float)take.width / take.height;
        var data = camera.GetUniversalAdditionalCameraData();
        data.renderPostProcessing = true;
        data.antialiasing = AntialiasingMode.SubpixelMorphologicalAntiAliasing;
        data.antialiasingQuality = AntialiasingQuality.High;
        var volume = new GameObject("Post").AddComponent<Volume>();
        volume.isGlobal = true;
        volume.profile.Add<Tonemapping>().mode.Override(TonemappingMode.Neutral);
        volume.profile.Add<ColorAdjustments>().postExposure.Override(take.ev);
        volume.profile.Add<Bloom>().intensity.Override(take.bloom);
        return camera;
    }

    static Material Surface(Part part, string dir, Dictionary<string, Texture2D> textures)
    {
        Material mat;
        if (part.owner == "sophia")
        {
            string path = $"Assets/Sophia/Materials/{part.material}.mat";
            var source = AssetDatabase.LoadAssetAtPath<Material>(path);
            if (!source || source.shader.name != "Sophia/GakumasToon_URP" || !source.shader.isSupported)
                throw new InvalidOperationException($"トゥーン材質を読み込めません {path}");
            mat = new Material(source);
        }
        else
        {
            mat = new Material(Shader.Find("Universal Render Pipeline/Lit"));
            mat.SetVector("_BaseColor", RGB(part.color));
            mat.SetFloat("_Cull", (float)(part.doubleSided ? CullMode.Off : CullMode.Back));
            mat.SetFloat("_Metallic", part.metallic);
            mat.SetFloat("_Smoothness", 1 - part.roughness);
            mat.EnableKeyword("_EMISSION");
            mat.SetVector("_EmissionColor", RGB(part.emission));
        }
        // 生の RGBA の先頭行を v=0 に置く。glTF の UV をそのまま使える。
        Texture2D texture = Texture2D.whiteTexture;
        if (part.texture.Length != 0 && !textures.TryGetValue(part.texture, out texture))
        {
            texture = new Texture2D(part.width, part.height, TextureFormat.RGBA32, true, false);
            texture.SetPixelData(File.ReadAllBytes(Path.Combine(dir, part.texture)), 0);
            texture.filterMode = FilterMode.Trilinear;
            texture.anisoLevel = 4;
            texture.Apply(true, true);
            textures.Add(part.texture, texture);
        }
        mat.SetTexture("_BaseMap", texture);
        mat.SetTextureScale("_BaseMap", Vector2.one);
        mat.SetTextureOffset("_BaseMap", Vector2.zero);
        return mat;
    }

    static T[] Read<T>(BinaryReader input, int count) where T : struct
    {
        int size = checked(Marshal.SizeOf<T>() * count);
        var bytes = input.ReadBytes(size);
        if (bytes.Length != size) throw new EndOfStreamException();
        return MemoryMarshal.Cast<byte, T>(bytes).ToArray();
    }

    static Vector3[] Points(BinaryReader input, int count)
    {
        Vector3[] points = Read<Vector3>(input, count);
        for (int i = 0; i < points.Length; i++) points[i].z *= -1;
        return points;
    }

    static float Align(Camera camera, Frame frame)
    {
        camera.transform.SetPositionAndRotation(Point(frame.eye),
            Quaternion.LookRotation(Point(frame.forward), Point(frame.up)));
        camera.fieldOfView = frame.fov;
        camera.nearClipPlane = frame.near;
        camera.farClipPlane = frame.far;
        float error = 0;
        for (int i = 0; i < frame.checks.Length; i += 5)
        {
            var pixel = camera.WorldToScreenPoint(Point(frame.checks, i));
            var expected = new Vector2(frame.checks[i + 3], frame.checks[i + 4]);
            error = Mathf.Max(error, Vector2.Distance(pixel, expected));
        }
        if (!(error < 0.01f)) throw new InvalidDataException($"カメラの投影誤差 {error} px");
        return error;
    }

    public static void Render()
    {
        string dir = Environment.GetEnvironmentVariable("SOPHIA_CAPTURE");
        var take = JsonUtility.FromJson<Take>(File.ReadAllText(Path.Combine(dir, "manifest.json")));
        var camera = SetUp(take);
        using var input = new BinaryReader(File.OpenRead(Path.Combine(dir, "geometry.bin")));
        var textures = new Dictionary<string, Texture2D>();
        var meshes = new List<Mesh>();
        foreach (var part in take.meshes)
        {
            var mesh = new Mesh { indexFormat = IndexFormat.UInt32 };
            mesh.MarkDynamic();
            mesh.vertices = new Vector3[part.count];
            mesh.uv = Read<Vector2>(input, part.count);
            mesh.triangles = Read<int>(input, part.indices);
            var go = new GameObject(part.owner);
            go.AddComponent<MeshFilter>().sharedMesh = mesh;
            go.AddComponent<MeshRenderer>().sharedMaterial = Surface(part, dir, textures);
            meshes.Add(mesh);
        }

        int w = take.width, h = take.height;
        var target = new RenderTexture(w, h, 24, RenderTextureFormat.ARGBHalf);
        var srgb = new RenderTexture(w, h, 0, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
        var image = new Texture2D(w, h, TextureFormat.RGB24, false);
        var report = new Report { ms = new double[take.frames.Length] };
        var previous = RenderTexture.active;
        try
        {
            camera.targetTexture = target;
            for (int i = 0; i < take.frames.Length; i++)
            {
                var frame = take.frames[i];
                foreach (var mesh in meshes)
                {
                    mesh.vertices = Points(input, mesh.vertexCount);
                    mesh.normals = Points(input, mesh.vertexCount);
                    mesh.RecalculateBounds();
                }
                report.maxErrorPixels = Mathf.Max(report.maxErrorPixels, Align(camera, frame));
                VolumeManager.instance.Update(camera.transform, 1);
                var timer = Stopwatch.StartNew();
                camera.Render();
                Graphics.Blit(target, srgb);
                RenderTexture.active = srgb;
                image.ReadPixels(new Rect(0, 0, w, h), 0, 0, false);
                report.ms[i] = timer.Elapsed.TotalMilliseconds;
                RenderTexture.active = previous;
                File.WriteAllBytes(Path.Combine(dir, $"unity-{frame.index:000}.png"), image.EncodeToPNG());
            }
            if (input.BaseStream.Position != input.BaseStream.Length)
                throw new InvalidDataException("頂点データとフレーム数が一致しません");
            File.WriteAllText(Path.Combine(dir, "unity.json"), JsonUtility.ToJson(report));
        }
        finally
        {
            RenderTexture.active = previous;
            camera.targetTexture = null;
            target.Release();
            srgb.Release();
        }
    }
}
