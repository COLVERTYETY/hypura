pub mod gguf;
pub mod metadata;
pub mod tensor_role;
// `safetensors` parser deleted as an unimplemented stub (always returned
// `bail!("Not yet implemented")`). Resurrect from git history when a real
// implementation is needed; GGUF is the only supported format today.
