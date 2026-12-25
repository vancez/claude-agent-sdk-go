package claudeagent

import (
	"context"
	"encoding/json"
	"errors"
	"iter"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestUserMessageMarshalsSteerFields(t *testing.T) {
	priority := UserMessagePriorityNext
	shouldQuery := true
	msg := UserMessage{
		Type:      "user",
		UUID:      "msg-123",
		SessionID: "sess-1",
		Message: APIUserMessage{
			Role: "user",
			Content: []UserContentBlock{
				{Type: "text", Text: "check tests too"},
			},
		},
		Priority:    &priority,
		Origin:      &MessageOrigin{Kind: MessageOriginKindHuman},
		ShouldQuery: &shouldQuery,
	}

	raw, err := json.Marshal(msg)
	require.NoError(t, err)

	var decoded map[string]interface{}
	require.NoError(t, json.Unmarshal(raw, &decoded))

	assert.Equal(t, "user", decoded["type"])
	assert.Equal(t, "msg-123", decoded["uuid"])
	assert.Equal(t, "sess-1", decoded["session_id"])
	assert.Equal(t, "next", decoded["priority"])
	assert.Equal(t, true, decoded["shouldQuery"])

	origin, ok := decoded["origin"].(map[string]interface{})
	require.True(t, ok, "origin should be serialized as an object")
	assert.Equal(t, "human", origin["kind"])
}

func TestStreamSendWithOptionsWritesPriorityAndOrigin(t *testing.T) {
	stream, transport, _ := newStreamControlTest(nil)
	stream.sessionID = "sess-steer"

	priority := UserMessagePriorityNext
	origin := &MessageOrigin{Kind: MessageOriginKindHuman}
	shouldQuery := true

	err := stream.SendWithOptions(context.Background(), "pivot to bug B", StreamSendOptions{
		UUID:        "steer-1",
		Priority:    &priority,
		Origin:      origin,
		ShouldQuery: &shouldQuery,
	})
	require.NoError(t, err)

	// Mutating caller values after SendWithOptions must not affect written message.
	priority = UserMessagePriorityLater
	origin.Kind = MessageOriginKindPeer
	shouldQuery = false

	written := transport.writtenMessages()
	require.Len(t, written, 1)

	userMsg, ok := written[0].(UserMessage)
	require.True(t, ok, "expected UserMessage, got %T", written[0])
	assert.Equal(t, "user", userMsg.Type)
	assert.Equal(t, "steer-1", userMsg.UUID)
	assert.Equal(t, "sess-steer", userMsg.SessionID)
	require.NotNil(t, userMsg.Priority)
	assert.Equal(t, UserMessagePriorityNext, *userMsg.Priority)
	require.NotNil(t, userMsg.Origin)
	assert.Equal(t, MessageOriginKindHuman, userMsg.Origin.Kind)
	require.NotNil(t, userMsg.ShouldQuery)
	assert.True(t, *userMsg.ShouldQuery)
	require.Len(t, userMsg.Message.Content, 1)
	assert.Equal(t, "pivot to bug B", userMsg.Message.Content[0].Text)
}

func TestStreamSendWithOptionsReturnsErrorWhenClosed(t *testing.T) {
	stream, transport, _ := newStreamControlTest(nil)
	require.NoError(t, stream.Close())

	err := stream.SendWithOptions(context.Background(), "hello", StreamSendOptions{})
	require.Error(t, err)
	var closedErr *ErrTransportClosed
	assert.True(t, errors.As(err, &closedErr))
	assert.Empty(t, transport.writtenMessages())
}

type capabilityTransport struct {
	mu      sync.Mutex
	written []Message
	inCh    chan Message
	closed  bool
}

func newCapabilityTransport() *capabilityTransport {
	return &capabilityTransport{
		inCh: make(chan Message, 16),
	}
}

func (t *capabilityTransport) Connect(ctx context.Context) error { return nil }

func (t *capabilityTransport) Write(ctx context.Context, msg Message) error {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.closed {
		return &ErrTransportClosed{}
	}
	t.written = append(t.written, msg)
	if req, ok := msg.(SDKControlRequest); ok && req.Request.Subtype == "initialize" {
		t.inCh <- SDKControlResponse{
			Type: "control_response",
			Response: SDKControlResponseBody{
				Subtype:   "success",
				RequestID: req.RequestID,
				Response: map[string]interface{}{
					"output_style": "default",
				},
			},
		}
	}
	return nil
}

func (t *capabilityTransport) ReadMessages(ctx context.Context) iter.Seq2[Message, error] {
	return func(yield func(Message, error) bool) {
		for {
			select {
			case <-ctx.Done():
				return
			case msg, ok := <-t.inCh:
				if !ok {
					return
				}
				if !yield(msg, nil) {
					return
				}
			}
		}
	}
}

func (t *capabilityTransport) EndInput() error { return nil }

func (t *capabilityTransport) Close() error {
	t.mu.Lock()
	defer t.mu.Unlock()
	if !t.closed {
		t.closed = true
		close(t.inCh)
	}
	return nil
}

func (t *capabilityTransport) IsReady() bool { return true }

func TestClientCapturesSystemInitCapabilitiesAndVersion(t *testing.T) {
	transport := newCapabilityTransport()
	client, err := NewClient(
		WithModel("claude-sonnet-4-5-20250929"),
		WithTransport(transport),
	)
	require.NoError(t, err)

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	require.NoError(t, client.Connect(ctx))
	defer client.Close()

	stream, err := client.Stream(ctx)
	require.NoError(t, err)
	defer stream.Close()

	assert.False(t, stream.HasCapability("msg_lifecycle_v1"))
	assert.Empty(t, stream.ClaudeCodeVersion())

	transport.inCh <- SystemMessage{
		Type:              "system",
		Subtype:           "init",
		SessionID:         "sess-cap",
		ClaudeCodeVersion: "2.1.303",
		Capabilities:      []string{"interrupt_receipt_v1", "msg_lifecycle_v1"},
	}

	gotInit := false
	for msg := range stream.Messages() {
		if sys, ok := msg.(SystemMessage); ok && sys.Subtype == "init" {
			gotInit = true
			assert.Equal(t, []string{"interrupt_receipt_v1", "msg_lifecycle_v1"}, sys.Capabilities)
			break
		}
	}
	require.True(t, gotInit)

	assert.True(t, client.HasCapability("msg_lifecycle_v1"))
	assert.True(t, stream.HasCapability("msg_lifecycle_v1"))
	assert.False(t, stream.HasCapability("nonexistent"))
	assert.Equal(t, "2.1.303", stream.ClaudeCodeVersion())
	assert.Equal(t, []string{"interrupt_receipt_v1", "msg_lifecycle_v1"}, stream.Capabilities())

	info := client.InitializationInfo()
	assert.Equal(t, "2.1.303", info.ClaudeCodeVersion)
	assert.Equal(t, []string{"interrupt_receipt_v1", "msg_lifecycle_v1"}, info.Capabilities)
}
