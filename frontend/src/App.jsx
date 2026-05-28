import { useState } from "react"
import axios from "axios"

export default function App() {

  const [file, setFile] = useState(null)

  const [loading, setLoading] =
    useState(false)

  const [result, setResult] =
    useState(null)

  const [sliceIndex, setSliceIndex] = useState(0)

  const handleUpload = async () => {

    if (!file) {

      alert("Please select ZIP file")

      return
    }

    const formData = new FormData()

    formData.append(
      "file",
      file
    )

    try {

      setLoading(true)

      const response =
        await axios.post(
          "http://127.0.0.1:8000/predict",
          formData,
          {
            headers: {
              "Content-Type":
                "multipart/form-data",
            },
          }
        )

      setResult(response.data)
      setSliceIndex(
        response.data.best_slice
      )

    } catch (error) {

      console.log(error)

      alert("Upload Failed")

    } finally {

      setLoading(false)
    }
  }

  return (

    <div className="min-h-screen bg-black text-white p-10">

      <div className="max-w-[1700px] mx-auto">

        <h1 className="text-6xl font-bold text-center mb-12">

          Brain Tumor AI

        </h1>

        <div className="grid grid-cols-1 xl:grid-cols-[0.9fr_1.4fr] gap-8">

          {/* LEFT PANEL */}

          <div className="bg-zinc-900 rounded-3xl p-8 shadow-2xl border border-zinc-800">

            <h2 className="text-3xl font-semibold mb-8">

              Upload MRI

            </h2>

            <div
              className="
                border-2
                border-dashed
                border-zinc-700
                object-contain
                rounded-2xl
                p-10
                text-center
                hover:border-blue-500
                transition
              "
            >

              <input
                type="file"
                accept=".zip"
                onChange={(e) =>
                  setFile(e.target.files[0])
                }
                className="mb-4"
              />

              <p className="text-zinc-400">

                Drag & Drop MRI ZIP

              </p>

            </div>

            <button
              onClick={handleUpload}
              className="
                mt-8
                w-full
                bg-blue-600
                hover:bg-blue-700
                transition
                py-4
                rounded-2xl
                text-xl
                font-semibold
              "
            >

              Run AI Inference


            </button>

            {
              result && (

                <div className="mt-10">

                  <h3 className="text-xl font-semibold mb-4 text-center">

                    MRI Slice Navigator

                  </h3>

                  <input
                    type="range"
                    min="0"
                    max={result.total_slices - 1}
                    value={sliceIndex}
                    onChange={(e) =>
                      setSliceIndex(
                        Number(e.target.value)
                      )
                    }
                    className="
                      w-full
                      accent-blue-500
                      cursor-pointer
                    "
                  />

                  <p className="text-center mt-3 text-lg">

                    Slice: {sliceIndex}

                  </p>

                </div>
              )
            }

            {
              loading && (

                <div className="mt-6 flex items-center gap-4">

                  <div
                    className="
                      w-6
                      h-6
                      border-4
                      border-blue-500
                      border-t-transparent
                      rounded-full
                      animate-spin
                    "
                  />

                  <p className="text-yellow-400">

                    Running AI Analysis...

                  </p>

                </div>
              )
            }

          </div>

          {/* RIGHT PANEL */}

          <div className="bg-zinc-900 rounded-3xl p-8 shadow-2xl border border-zinc-800">

            <h2 className="text-3xl font-semibold mb-8">

              Prediction Result

            </h2>

            {
              result ? (

                <div>

                  <div className="flex items-center gap-4 mb-6">

                    <div
                      className="
                        bg-red-500
                        px-4
                        py-2
                        rounded-full
                        font-semibold
                      "
                    >

                      Tumor Detected

                    </div>

                  </div>

                  <div className="space-y-3 text-lg">

                    <div>

                      <span className="font-semibold">
                        Tumor Classes:
                      </span>

                      <div className="flex flex-wrap gap-2 mt-3">

                        {result.tumor_names.map((tumor) => (

                          <span
                            key={tumor}
                            className="
                              bg-blue-500/20
                              text-blue-300
                              px-3
                              py-1
                              rounded-full
                              text-sm
                            "
                          >

                            {tumor}

                          </span>

                        ))}

                      </div>

                    </div>

                    <p>

                      <span className="font-semibold">
                        Best Slice:
                      </span>

                      {" "}

                      {result.best_slice}

                      {" / "}

                      {result.total_slices}

                    </p>

                    <p>

                      <span className="font-semibold">
                        Confidence:
                      </span>

                      {" "}

                      {result.confidence}%

                    </p>

                    <p>

                      <span className="font-semibold">
                        Tumor Volume:
                      </span>

                      {" "}

                      {result.tumor_volume} cm³

                    </p>

                  </div>

                  <div className="mt-10">

                    <h3 className="text-center mb-4 text-2xl font-semibold">
                      MRI Tumor Overlay Visualization
                    </h3>

                    <div
                      className="
                        rounded-3xl
                        border
                        border-zinc-700
                        shadow-2xl
                        overflow-hidden
                        bg-black
                        flex
                        items-center
                        justify-center
                        h-[700px]
                      "
                    >

                      <img
                        src={
                          `http://127.0.0.1:8000/result/slices/${sliceIndex}.png`
                        }
                        alt="Slice"
                        className="
                          w-full
                          h-full
                          object-contain
                        "
                      />

                    </div>

                  </div>

                </div>

              ) : (

                <div
                  className="
                    h-full
                    flex
                    items-center
                    justify-center
                    text-zinc-500
                    text-xl
                  "
                >

                  No Prediction Yet

                </div>
              )
            }

          </div>

        </div>

      </div>

    </div>
  )
}
