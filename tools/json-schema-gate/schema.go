package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"math/big"
)

// validateSchema is a compact JSON Schema validator for the subset compiled by
// the engine's json_schema_mask.hpp (type unions, properties/required,
// boolean additionalProperties, items, const, enum, anyOf/oneOf).
func validateSchema(schema any, value any) error {
	switch s := schema.(type) {
	case bool:
		if !s {
			return fmt.Errorf("schema false")
		}
		return nil
	case map[string]any:
		return validateObjectSchema(s, value)
	default:
		return fmt.Errorf("schema must be object or boolean")
	}
}

func validateObjectSchema(s map[string]any, value any) error {
	if t, ok := s["type"]; ok {
		if !matchesType(t, value) {
			return fmt.Errorf("type mismatch: got %s", jsonKind(value))
		}
	}
	if c, ok := s["const"]; ok && !jsonEqual(c, value) {
		return fmt.Errorf("const mismatch")
	}
	if e, ok := s["enum"].([]any); ok {
		found := false
		for _, want := range e {
			if jsonEqual(want, value) {
				found = true
				break
			}
		}
		if !found {
			return fmt.Errorf("enum mismatch")
		}
	}
	if anyOf, ok := s["anyOf"].([]any); ok {
		okAny := false
		for _, sub := range anyOf {
			if validateSchema(sub, value) == nil {
				okAny = true
				break
			}
		}
		if !okAny {
			return fmt.Errorf("anyOf mismatch")
		}
	}
	if oneOf, ok := s["oneOf"].([]any); ok {
		n := 0
		for _, sub := range oneOf {
			if validateSchema(sub, value) == nil {
				n++
			}
		}
		if n != 1 {
			return fmt.Errorf("oneOf matched %d", n)
		}
	}
	switch v := value.(type) {
	case map[string]any:
		props, _ := s["properties"].(map[string]any)
		if req, ok := s["required"].([]any); ok {
			for _, r := range req {
				name, _ := r.(string)
				if _, present := v[name]; !present {
					return fmt.Errorf("missing required %q", name)
				}
			}
		}
		additional, hasAdditional := s["additionalProperties"]
		for k, child := range v {
			ps, known := props[k]
			if !known {
				if hasAdditional {
					if b, ok := additional.(bool); ok && !b {
						return fmt.Errorf("unexpected property %q", k)
					}
					if _, ok := additional.(bool); !ok {
						if err := validateSchema(additional, child); err != nil {
							return fmt.Errorf("%s: %w", k, err)
						}
					}
				}
				continue
			}
			if err := validateSchema(ps, child); err != nil {
				return fmt.Errorf("%s: %w", k, err)
			}
		}
	case []any:
		if items, ok := s["items"]; ok {
			for i, child := range v {
				if err := validateSchema(items, child); err != nil {
					return fmt.Errorf("[%d]: %w", i, err)
				}
			}
		}
	}
	return nil
}

func jsonKind(v any) string {
	switch v.(type) {
	case nil:
		return "null"
	case bool:
		return "boolean"
	case string:
		return "string"
	case json.Number:
		return "number"
	case []any:
		return "array"
	case map[string]any:
		return "object"
	default:
		return fmt.Sprintf("%T", v)
	}
}

func matchesType(t any, v any) bool {
	switch tt := t.(type) {
	case string:
		return matchOneType(tt, v)
	case []any:
		for _, x := range tt {
			if name, ok := x.(string); ok && matchOneType(name, v) {
				return true
			}
		}
	}
	return false
}

func matchOneType(t string, v any) bool {
	switch t {
	case "null":
		return v == nil
	case "boolean":
		_, ok := v.(bool)
		return ok
	case "string":
		_, ok := v.(string)
		return ok
	case "array":
		_, ok := v.([]any)
		return ok
	case "object":
		_, ok := v.(map[string]any)
		return ok
	case "number":
		_, ok := v.(json.Number)
		return ok
	case "integer":
		n, ok := v.(json.Number)
		if !ok {
			return false
		}
		r, ok := new(big.Rat).SetString(n.String())
		return ok && r.IsInt()
	}
	return false
}

func jsonEqual(a, b any) bool {
	ab, err := json.Marshal(a)
	if err != nil {
		return false
	}
	bb, err := json.Marshal(b)
	if err != nil {
		return false
	}
	return string(ab) == string(bb)
}

func decodeJSONValue(raw []byte) (any, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return nil, err
	}
	if _, err := dec.Token(); err != io.EOF {
		return nil, fmt.Errorf("trailing JSON")
	}
	return v, nil
}
