use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyModule};
use numpy::{PyArray, PyArray1, PyArray2, PyArrayMethods};
use std::collections::HashMap;
use xdf::{XDFFile, Stream as RustStream, Values as RustValues};
use xmltree::Element;

pyo3::import_exception!(fastxdf, XDFError);

#[pyclass]
struct Stream {
    #[pyo3(get)]
    pub info: Py<PyAny>,
    #[pyo3(get)]
    pub time_series: Py<PyAny>,
    #[pyo3(get)]
    pub time_stamps: Py<PyAny>,
    #[pyo3(get)]
    pub name: Option<String>,
    #[pyo3(get)]
    pub r#type: Option<String>,
    #[pyo3(get)]
    pub channel_count: u32,
    #[pyo3(get)]
    pub nominal_srate: Option<f64>,
}

#[pyclass]
struct Header {
    #[pyo3(get)]
    pub info: Py<PyAny>,
    #[pyo3(get)]
    pub version: f32,
}

fn xml_to_dict<'py>(py: Python<'py>, element: &Element) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(bound(py));
    
    // Attributes
    for (k, v) in &element.attributes {
        dict.set_item(format!("@{}", k), v)?;
    }
    
    // Children
    let mut children_by_tag: HashMap<String, Vec<&Element>> = HashMap::new();
    for child in element.children.iter().filter_map(|c| c.as_element()) {
        children_by_tag.entry(child.name.clone()).or_default().push(child);
    }
    
    for (tag, children) in children_by_tag {
        let py_children = PyList::empty(bound(py));
        for child in children {
            let has_element_children = child.children.iter().any(|c| c.as_element().is_some());
            
            if !has_element_children {
                let text = child.get_text().map(|t| t.to_string()).unwrap_or_default();
                if child.attributes.is_empty() {
                    // Simple text element
                    py_children.append(text)?;
                } else {
                    // Text element with attributes
                    let d = xml_to_dict(py, child)?;
                    if !text.is_empty() {
                        d.set_item("#text", text)?;
                    }
                    py_children.append(d)?;
                }
            } else {
                // Nested element
                py_children.append(xml_to_dict(py, child)?)?;
            }
        }
        dict.set_item(tag, py_children)?;
    }
    
    Ok(dict)
}

// Helper to get Bound from Python
fn bound<'py>(py: Python<'py>) -> Python<'py> {
    py
}

#[pyfunction]
fn load_xdf(py: Python, path: &str) -> PyResult<(Py<PyList>, Py<Header>)> {
    let bytes = std::fs::read(path).map_err(|e| {
        PyErr::new::<pyo3::exceptions::PyIOError, _>(format!("Could not read file {}: {}", path, e))
    })?;
    
    let xdf_file = XDFFile::from_bytes(&bytes).map_err(|e| {
        PyErr::new::<XDFError, _>(format!("XDF Parse Error: {}", e))
    })?;
    
    let streams = PyList::empty(py);
    for rust_stream in xdf_file.streams {
        let stream = convert_stream(py, rust_stream)?;
        streams.append(Bound::new(py, stream)?)?;
    }
    
    let header = Header {
        info: xml_to_dict(py, &xdf_file.header)?.into_any().unbind(),
        version: xdf_file.version,
    };
    
    Ok((streams.unbind(), Bound::new(py, header)?.unbind()))
}

fn convert_stream(py: Python, rust_stream: RustStream) -> PyResult<Stream> {
    let name = rust_stream.name.as_ref().map(|s| s.to_string());
    let stream_type = rust_stream.r#type.as_ref().map(|s| s.to_string());
    let channel_count = rust_stream.channel_count;
    let nominal_srate = rust_stream.nominal_srate;
    
    let info = xml_to_dict(py, &rust_stream.header)?;
    
    let n_samples = rust_stream.samples.len();
    let n_channels = rust_stream.channel_count as usize;
    
    let time_stamps = PyArray1::from_iter(py, rust_stream.samples.iter().map(|s| s.timestamp.unwrap_or(0.0)));
    
    let time_series = if n_samples == 0 {
        PyArray2::<f64>::zeros(py, [0, 0], false).into_any().unbind()
    } else {
        match &rust_stream.samples[0].values {
            RustValues::Int8(_) => {
                let mut data = Vec::with_capacity(n_samples * n_channels);
                for s in rust_stream.samples {
                    if let RustValues::Int8(v) = s.values {
                        data.extend_from_slice(&v);
                    }
                }
                PyArray::from_vec(py, data).reshape((n_samples, n_channels)).map_err(|e| {
                     PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("Reshape error: {:?}", e))
                })?.into_any().unbind()
            }
            RustValues::Int16(_) => {
                let mut data = Vec::with_capacity(n_samples * n_channels);
                for s in rust_stream.samples {
                    if let RustValues::Int16(v) = s.values {
                        data.extend_from_slice(&v);
                    }
                }
                PyArray::from_vec(py, data).reshape((n_samples, n_channels)).map_err(|e| {
                     PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("Reshape error: {:?}", e))
                })?.into_any().unbind()
            }
            RustValues::Int32(_) => {
                let mut data = Vec::with_capacity(n_samples * n_channels);
                for s in rust_stream.samples {
                    if let RustValues::Int32(v) = s.values {
                        data.extend_from_slice(&v);
                    }
                }
                PyArray::from_vec(py, data).reshape((n_samples, n_channels)).map_err(|e| {
                     PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("Reshape error: {:?}", e))
                })?.into_any().unbind()
            }
            RustValues::Int64(_) => {
                let mut data = Vec::with_capacity(n_samples * n_channels);
                for s in rust_stream.samples {
                    if let RustValues::Int64(v) = s.values {
                        data.extend_from_slice(&v);
                    }
                }
                PyArray::from_vec(py, data).reshape((n_samples, n_channels)).map_err(|e| {
                     PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("Reshape error: {:?}", e))
                })?.into_any().unbind()
            }
            RustValues::Float32(_) => {
                let mut data = Vec::with_capacity(n_samples * n_channels);
                for s in rust_stream.samples {
                    if let RustValues::Float32(v) = s.values {
                        data.extend_from_slice(&v);
                    }
                }
                PyArray::from_vec(py, data).reshape((n_samples, n_channels)).map_err(|e| {
                     PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("Reshape error: {:?}", e))
                })?.into_any().unbind()
            }
            RustValues::Float64(_) => {
                let mut data = Vec::with_capacity(n_samples * n_channels);
                for s in rust_stream.samples {
                    if let RustValues::Float64(v) = s.values {
                        data.extend_from_slice(&v);
                    }
                }
                PyArray::from_vec(py, data).reshape((n_samples, n_channels)).map_err(|e| {
                     PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("Reshape error: {:?}", e))
                })?.into_any().unbind()
            }
            RustValues::String(_) => {
                let list = PyList::empty(py);
                for s in rust_stream.samples {
                    if let RustValues::String(v) = s.values {
                        list.append(v)?;
                    }
                }
                list.into_any().unbind()
            }
        }
    };
    
    Ok(Stream {
        info: info.into_any().unbind(),
        time_series,
        time_stamps: time_stamps.into_any().unbind(),
        name,
        r#type: stream_type,
        channel_count,
        nominal_srate,
    })
}

#[pymodule]
fn _fastxdf(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("XDFError", m.py().get_type::<pyo3::exceptions::PyException>())?;
    m.add_function(wrap_pyfunction!(load_xdf, m)?)?;
    m.add_class::<Stream>()?;
    m.add_class::<Header>()?;
    Ok(())
}
